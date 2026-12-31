# SPDX-License-Identifier: Apache-2.0
"""Compare pinned vllm-metal QSA sources with full-head MLX experiments."""

import argparse
import hashlib
import json
import random
import statistics
import time
from functools import lru_cache
from pathlib import Path

import mlx.core as mx

ROOT = Path(__file__).resolve().parent / "reference"
Q, KV, D, PAGE, GROUP, TOP = 16, 2, 256, 16, 4, 512
DIGESTS = {
    "qsa_sparse_attention": "959e6a9dc453c9f9f1ab7ecf8af50f7393e2c8f69bafb94d61fc6f854805a6a5",
    "qsa_sparse_attention_reduce": "b2b1fd756718d0272d5c34218e2f9246de421f030f87f811ee37efda03a67b17",
}


def read(name):
    blob = (ROOT / (name + ".metal")).read_bytes()
    if hashlib.sha256(blob).hexdigest() != DIGESTS[name]:
        raise ValueError("Expected vllm-metal 31d4205a sources")
    return blob.decode()


def direct_io(src):
    # Full GQA tiles only. Q and the partial output each have eight valid rows.
    assert Q // KV == 8
    src = (
        src[: src.index("for (int i = int(tid); i < BLOCK_H")]
        + src[src.index("vec2T Qreg") :]
    )
    src = src.replace(
        "K_smem + (d_base + dd) * 8, LD", "q_base + (d_base + dd) * 8, D_SIZE"
    )
    src = src.replace(
        "threadgroup_barrier(mem_flags::mem_threadgroup);\n\n// Column", "\n// Column"
    )
    src = src[: src.index("threadgroup float* O_smem")] + """
    auto dst = out + ((int64_t(row)*NUM_Q_HEADS + q_head_base)*splits + split)*D_SIZE;
    #pragma unroll
    for (int j=0; j<TD_O; ++j) {
        simdgroup_matrix<float,8,8> tile;
        reinterpret_cast<thread vec2F&>(tile.thread_elements())=Oreg[j];
        simdgroup_store(tile,dst+(d_base+j)*8,splits*D_SIZE);
    }
    """
    return "// Modified for a full 8-head tile and FP32 split outputs.\n" + src


@lru_cache(None)
def kernel(direct):
    src = read("qsa_sparse_attention")
    if direct:
        src = direct_io(src)
    return mx.fast.metal_kernel(
        name="lab_qsa_" + str(int(direct)),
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
        output_names=["out", "stats"],
        source=src,
        header="#define QSA_PARTIAL 1\n#include <metal_simdgroup>\n#include <metal_simdgroup_matrix>\nusing namespace metal;\n",
        ensure_row_contiguous=False,
    )


@lru_cache(None)
def reduce_kernel(wide):
    src = read("qsa_sparse_attention_reduce")
    if wide:
        src = """
        const int lane = thread_index_in_simdgroup;
        const int h = threadgroup_position_in_grid.y;
        const int col = threadgroup_position_in_grid.z*32 + lane;
        const int base = h*SPLITS;
        float2 metadata[SPLITS/32];
        float peak = -INFINITY;
        #pragma unroll
        for (int i=0; i<SPLITS/32; ++i) {
            int offset=(base+i*32+lane)*2;
            metadata[i]=float2(stats[offset],stats[offset+1]);
            peak=max(peak,metadata[i].x);
        }
        peak=simd_max(peak);
        float z=0.0f;
        float acc=0.0f;
        #pragma unroll
        for (int i=0; i<SPLITS/32; ++i) {
            float w=metadata[i].y>0 ? fast::exp2((metadata[i].x-peak)*M_LOG2E_F) : 0.f;
            z += w*metadata[i].y;
            #pragma unroll 4
            for (int s=0; s<32; ++s) {
                float gain=simd_shuffle(w,ushort(s));
                if (gain>0) acc+=gain*partials[(base+i*32+s)*D_SIZE+col];
            }
        }
        float denom=simd_sum(z);
        out[h*D_SIZE+col]=T(denom>0 ? acc/denom : 0.0f);
        """
    return mx.fast.metal_kernel(
        name="lab_reduce_" + str(int(wide)),
        input_names=["partials", "stats"],
        output_names=["out"],
        source=src,
        header="#include <metal_simdgroup>\nusing namespace metal;\n",
        ensure_row_contiguous=False,
    )


def run(inputs, variant):
    direct, splits, wide, *sizes = variant
    dtype = inputs[0].dtype
    template = list(
        {
            "T": dtype,
            "D_SIZE": D,
            "NUM_Q_HEADS": Q,
            "GQA_FACTOR": Q // KV,
            "GROUP": GROUP,
            "BLOCK_SIZE": PAGE,
            "TOPK_GROUPS": TOP,
            "TILE_KV": sizes[0] if sizes else 16,
        }.items()
    )
    pair = kernel(direct)(
        inputs=inputs,
        template=template,
        grid=(128 * splits, 1, KV),
        threadgroup=(128, 1, 1),
        output_shapes=[(1, Q, splits, D), (1, Q, splits, 2)],
        output_dtypes=[mx.float32, mx.float32],
    )
    return reduce_kernel(wide)(
        inputs=pair,
        template=template[:2] + ([("SPLITS", splits)] if wide else []),
        grid=(32, Q, D // 32),
        threadgroup=(32, 1, 1),
        output_shapes=[(1, Q, D)],
        output_dtypes=[dtype],
    )[0]


def case(n, rng, dtype):
    pages = (n + PAGE - 1) // PAGE
    table = list(range(pages))
    rng.shuffle(table)
    groups = sorted(rng.sample(range(n // GROUP), min(n // GROUP, TOP)))
    positions = [g * GROUP + i for g in groups for i in range(GROUP)] + list(
        range(n - n % GROUP, n)
    )
    offsets = mx.array([table[i // PAGE] * PAGE + i % PAGE for i in positions])
    q = mx.random.normal((1, Q, D), dtype=dtype)
    k, v = [mx.random.normal((pages, PAGE, KV, D), dtype=dtype) for _ in range(2)]
    args = [
        q,
        k,
        v,
        mx.array([table]),
        mx.array([0]),
        mx.array([[-1] * (TOP - len(groups)) + groups]),
        mx.array([n]),
        mx.array([D**-0.5]),
    ]
    mx.eval(args)
    # Independent dense reference over only the selected logical positions.
    keys, values = [
        x.reshape(-1, KV, D)[offsets].transpose(1, 0, 2).astype(mx.float32)
        for x in (k, v)
    ]
    scores = q.reshape(KV, Q // KV, D).astype(mx.float32) @ keys.transpose(0, 2, 1)
    ref = (mx.softmax(scores * D**-0.5, axis=-1) @ values).reshape(1, Q, D)
    mx.eval(ref)
    return args, ref


variants = {
    "upstream": (False, 32, False),
    "direct": (True, 32, False),
    "wide32": (True, 32, True),
    "wide64": (True, 64, True),
    "wide128": (True, 128, True),
}

variants.update(
    {
        "tiles8": (True, 32, False, 8),
        "tiles32": (True, 32, False, 32),
        "splits16": (True, 16, False),
        "splits8": (True, 8, False),
        "tiles32s16": (True, 16, False, 32),
    }
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--lengths",
        nargs="+",
        type=int,
        default=[131072, 260096, 254003, 128000, 254000],
    )
    p.add_argument("--rounds", type=int, default=21)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--out", default="results/qsa.json")
    p.add_argument("--bf16", action="store_true")
    opts = p.parse_args()
    rng = random.Random(754)
    mx.random.seed(111)
    mx.set_cache_limit(1024**3)
    data = {}
    for n in opts.lengths:
        args, ref = case(n, rng, mx.bfloat16 if opts.bf16 else mx.float16)
        expected = run(args, variants["upstream"])
        mx.eval(expected)
        checks = {}
        for name, variant in variants.items():
            y = run(args, variant)
            err = mx.max(mx.abs(y.astype(mx.float32) - ref)).item()
            delta = mx.max(mx.abs(y.astype(mx.float32) - expected)).item()
            checks[name] = {"max_err": err, "max_delta": delta}
            if not (err < 0.004 and delta < 0.004):
                raise AssertionError((n, name, checks))
        samples = {k: [] for k in variants}
        queries = [
            mx.random.normal((1, Q, D), dtype=args[0].dtype) for _ in range(opts.batch)
        ]
        mx.eval(queries)
        sets = [[q, *args[1:]] for q in queries]
        for r in range(-3, opts.rounds):
            order = list(variants)
            rng.shuffle(order)
            for name in order:
                start = time.perf_counter_ns()
                results = [run(inputs, variants[name]) for inputs in sets]
                mx.eval(results)
                us = (time.perf_counter_ns() - start) / 1000 / opts.batch
                if r >= 0:
                    samples[name].append(us)
        data[n] = {"checks": checks, "samples_us": samples}
        print(
            n,
            {k: round(statistics.median(v), 2) for k, v in samples.items()},
            checks,
            flush=True,
        )
        Path(opts.out).parent.mkdir(parents=True, exist_ok=True)
        Path(opts.out).write_text(
            json.dumps({"options": vars(opts), "results": data}, indent=2)
        )
        del args, sets


if __name__ == "__main__":
    main()
