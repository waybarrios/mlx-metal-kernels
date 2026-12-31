# SPDX-License-Identifier: Apache-2.0
"""Compare sparse attention over the last rows of long, prepopulated KV caches."""

import argparse
import json
import random
import statistics
import time
from functools import lru_cache
from pathlib import Path

import mlx.core as mx
from mlx_vlm.models.qwen4_exp.qsa_kernel import qsa_sparse_attention

from benchmarks.bench_qsa import GROUP, KV, PAGE, TOP, D, Q, read
from mlx_metal_kernels import sparse_attention


@lru_cache(None)
def prefill_kernel(mode):
    src = read("qsa_sparse_attention")
    assert mode == "upstream"
    return mx.fast.metal_kernel(
        name="prefill_" + mode,
        input_names=[
            "queries",
            "k_cache",
            "v_cache",
            "block_tables",
            "row_requests",
            "selected_groups",
            "query_ends",
            "scale",
        ],
        output_names=["out"],
        source=src,
        header="#define QSA_PARTIAL 0\n#include <metal_simdgroup>\n#include <metal_simdgroup_matrix>\nusing namespace metal;\n",
        ensure_row_contiguous=False,
    )


def inputs(n, rows, rng, dtype, packed, shared=0, isolated=False):
    assert rows >= 32 and n >= rows and n % PAGE == 0
    q = mx.random.normal((1, Q, rows, D), dtype=dtype)
    k, v = [mx.random.normal((1, KV, n, D), dtype=dtype) for _ in range(2)]
    ends = list(range(n - rows + 1, n + 1))

    if shared and ends[0] // GROUP < TOP:
        raise ValueError("Shared history needs at least 2048 previous tokens")
    # Keep the physical layout identical across locality conditions for a given seed.
    sampler = random.Random(rng.getrandbits(64)) if isolated else rng
    common = set(sampler.sample(range(ends[0] // GROUP), TOP * shared // 100))

    def select(end):
        count = min(TOP, end // GROUP)
        if not common:
            return [-1] * (TOP - count) + sorted(
                sampler.sample(range(end // GROUP), count)
            )
        chosen = common.copy()
        while len(chosen) < count:
            chosen.add(sampler.randrange(end // GROUP))
        return sorted(chosen)

    groups = mx.array([[select(end) for end in ends]])
    table = list(range(n // PAGE))
    rng.shuffle(table)
    inverse = [0] * len(table)
    for logical, physical in enumerate(table):
        inverse[physical] = logical

    def paged(x):
        return mx.contiguous(
            x[0].transpose(1, 0, 2).reshape(-1, PAGE, KV, D)[mx.array(inverse)]
        )

    kp, vp = paged(k), paged(v)
    if packed:
        # Replicate the per-page indexer padding and interleaved K/V head rows.
        page_data = mx.concatenate([kp, vp], axis=-1).transpose(0, 2, 1, 3)
        padding = (PAGE // GROUP + GROUP) * 128
        padded = mx.pad(page_data.reshape(len(table), -1), [(0, 0), (0, padding)])
        page_view = padded[:, :-padding].reshape(page_data.shape).transpose(0, 2, 1, 3)
        kp, vp = page_view[..., :D], page_view[..., D:]
        mx.eval(kp, vp)
        probe = mx.fast.metal_kernel(
            name="page_probe",
            input_names=["a", "b"],
            output_names=["s"],
            source="uint i=thread_position_in_grid.x; s[i]=a_strides[i]; s[i+4]=b_strides[i];",
            ensure_row_contiguous=False,
        )
        strides = probe(
            inputs=[kp, vp],
            grid=(4, 1, 1),
            threadgroup=(4, 1, 1),
            output_shapes=[(8,)],
            output_dtypes=[mx.int32],
        )[0].tolist()
        assert (
            strides == [2 * PAGE * KV * D + padding, 2 * D, 2 * PAGE * D, 1] * 2
        ), strides
    args = (
        q,
        k,
        v,
        groups,
        mx.array([ends]),
        kp,
        vp,
        mx.array([table]),
        mx.zeros((rows,), mx.int32),
        mx.array([D**-0.5]),
    )
    mx.eval(*args)
    return args


def execute(args, mode, tile):
    q, k, v, groups, ends, kp, vp, table, requests, scale = args
    rows = q.shape[2]
    if mode == "mlx_vlm":
        return qsa_sparse_attention(
            q, k, v, groups, ends, scale=D**-0.5, block_size=GROUP
        )
    if mode == "linear4":
        kp, vp = k, v
        groups = mx.sort(groups, axis=-1)
    q = mx.contiguous(q[0].transpose(1, 0, 2))
    if mode != "upstream":
        metadata = (
            {}
            if mode == "linear4"
            else {"block_tables": table, "row_requests": requests}
        )
        result = sparse_attention(q, kp, vp, groups[0], ends[0], **metadata)
        return mx.contiguous(result.transpose(1, 0, 2)[None])
    template = list(
        {
            "T": q.dtype,
            "D_SIZE": D,
            "NUM_Q_HEADS": Q,
            "GQA_FACTOR": Q // KV,
            "GROUP": GROUP,
            "BLOCK_SIZE": PAGE,
            "TOPK_GROUPS": TOP,
            "TILE_KV": tile,
        }.items()
    )
    result = prefill_kernel(mode)(
        inputs=[q, kp, vp, table, requests, groups[0], ends[0], scale],
        template=template,
        grid=(128, rows, KV),
        threadgroup=(128, 1, 1),
        output_shapes=[q.shape],
        output_dtypes=[q.dtype],
    )[0]
    return mx.contiguous(result.transpose(1, 0, 2)[None])


def reference(args, row):
    q, k, v, groups, ends, *_ = args
    end = ends[0, row].item()
    offsets = mx.array(
        [g * GROUP + i for g in groups[0, row].tolist() if g >= 0 for i in range(GROUP)]
        + list(range(end - end % GROUP, end))
    )
    keys, values = [mx.take(x[0], offsets, axis=1).astype(mx.float32) for x in (k, v)]
    queries = q[0, :, row].reshape(KV, Q // KV, 1, D).astype(mx.float32)
    scores = mx.sum(queries * keys[:, None], axis=-1)
    return mx.sum(
        mx.softmax(scores * D**-0.5, axis=-1)[..., None] * values[:, None], axis=2
    ).reshape(Q, D)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=128)
    parser.add_argument("--rounds", type=int, default=21)
    parser.add_argument(
        "--lengths", nargs="+", type=int, default=[131072, 260096, 128000, 254000]
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--shared", type=int, choices=[0, 75, 100], default=0)
    parser.add_argument("--packed", action="store_true")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--out", default="results/prefill_qsa.json")
    opts = parser.parse_args()
    mx.set_cache_limit(1024**3)
    mx.random.seed(opts.seed if opts.seed is not None else 111)
    rng = random.Random(opts.seed if opts.seed is not None else 97)
    variants = {
        "mlx_vlm": ("mlx_vlm", 0),
        "upstream": ("upstream", 16),
        "group4": ("group4", 16),
        "linear4": ("linear4", 16),
    }
    data = {}
    for n in opts.lengths:
        args = inputs(
            n,
            opts.rows,
            rng,
            mx.bfloat16 if opts.bf16 else mx.float16,
            opts.packed,
            opts.shared,
            opts.seed is not None,
        )
        checks = {}
        upstream = execute(args, *variants["upstream"])
        refs = {i: reference(args, i) for i in [0, 1, 2, 3, opts.rows - 1]}
        for name, variant in variants.items():
            out = execute(args, *variant).astype(mx.float32)
            mx.eval(out)
            error = max(
                mx.max(mx.abs(out[0, :, i] - ref)).item() for i, ref in refs.items()
            )
            delta = mx.max(mx.abs(out - upstream)).item()
            if (name != "mlx_vlm" and delta != 0.0) or not (
                error < (0.02 if n <= 2048 else 0.004)
                and delta < (0.02 if n <= 2048 else 0.004)
            ):
                raise AssertionError((n, name, error, delta))
            checks[name] = {"max_err": error, "max_delta": delta}
        samples = {k: [] for k in variants}
        for r in range(-3, opts.rounds):
            order = list(variants)
            rng.shuffle(order)
            for name in order:
                start = time.perf_counter_ns()
                y = execute(args, *variants[name])
                mx.eval(y)
                ms = (time.perf_counter_ns() - start) / 1e6
                if r >= 0:
                    samples[name].append(ms)
        data[n] = {"checks": checks, "samples_ms": samples}
        print(
            n,
            {k: round(statistics.median(v), 3) for k, v in samples.items()},
            checks,
            flush=True,
        )
        Path(opts.out).parent.mkdir(parents=True, exist_ok=True)
        Path(opts.out).write_text(
            json.dumps({"options": vars(opts), "results": data}, indent=2)
        )
        del args


if __name__ == "__main__":
    main()
