# SPDX-License-Identifier: Apache-2.0
import re
from pathlib import Path

import mlx.core as mx
import pytest

from mlx_metal_kernels import chunk_means, sparse_attention, top_p_top_k
from mlx_metal_kernels._source import source


@pytest.mark.parametrize("size", [0, 1, 31, 32, 33, 4097, 131072, 260096])
def test_means(size):
    x = mx.arange(size * 2, dtype=mx.float32)[::2]
    expected = [i * 2 + min(size - i, 32) - 1 for i in range(0, size, 32)]
    assert chunk_means(x).tolist() == expected


def test_custom_mean_and_validation():
    assert chunk_means(mx.arange(5, dtype=mx.float16), 3).tolist() == [1, 3.5]
    with pytest.raises(ValueError):
        chunk_means(mx.ones((10,)), 0)


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16, mx.float32])
def test_filter(dtype):
    x = mx.log(mx.array([[0.05, 0.1, 0.25, 0.6], [0.6, 0.1, 0.25, 0.05]], dtype=dtype))
    assert mx.isfinite(top_p_top_k(x, 0.8, 3)).tolist() == [
        [False, False, True, True],
        [True, False, True, False],
    ]
    assert mx.isfinite(top_p_top_k(x, 0.99, 1)).tolist() == [
        [False, False, False, True],
        [True, False, False, False],
    ]
    with pytest.raises(ValueError):
        top_p_top_k(x, 0.9, 4)


def dense_reference(q, k, v, positions):
    # One independent softmax for each head, with KV shared in groups of eight.
    q = q.reshape(2, 8, 1, 256).astype(mx.float32)
    k, v = [mx.take(t, mx.array(positions), axis=1).astype(mx.float32) for t in (k, v)]
    scores = mx.sum(q * k[:, None], axis=-1) / 16
    return mx.sum(mx.softmax(scores, axis=-1)[..., None] * v[:, None], axis=2).reshape(
        16, 256
    )


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("strided", [True, False])
def test_linear_and_paged_attention(dtype, strided):
    mx.random.seed(42)
    q = mx.random.normal((4, 16, 256), dtype=dtype)
    k = mx.random.normal((1, 2, 32, 256), dtype=dtype)
    v = mx.random.normal((1, 2, 32, 512 if strided else 256), dtype=dtype)[
        ..., :: 2 if strided else 1
    ]
    groups = mx.array([[-1, -1, -1, -1], [-1, -1, 0, 2], [0, 2, 4, 5], [1, 2, 4, 7]])
    ends = mx.array([3, 14, 25, 32])
    linear = sparse_attention(q, k, v, groups, ends)

    def pages(x):
        return x[0].transpose(1, 0, 2).reshape(2, 16, 2, 256)[mx.array([1, 0])]

    paged = sparse_attention(
        q,
        pages(k),
        pages(v),
        groups,
        ends,
        block_tables=mx.array([[1, 0]]),
        row_requests=mx.zeros((4,), dtype=mx.int32),
    )
    assert mx.array_equal(linear, paged).item()
    for i, (ids, end) in enumerate(zip(groups.tolist(), ends.tolist())):
        positions = [4 * g + j for g in ids if g >= 0 for j in range(4)] + list(
            range(end - end % 4, end)
        )
        ref = dense_reference(q[i], k[0], v[0], positions)
        assert mx.allclose(
            linear[i].astype(mx.float32), ref, rtol=0.01, atol=0.005
        ).item()


def test_page_bounds_and_bad_shapes():
    q = mx.ones((5, 16, 256), dtype=mx.float16)
    k = mx.ones((1, 16, 2, 256), dtype=q.dtype)
    groups = mx.array([[-1, -1, -1, 0]] * 5)
    ends = mx.array([4, 4, 4, 4, 17])
    y = sparse_attention(
        q,
        k,
        k,
        groups,
        ends,
        block_tables=mx.array([[0], [-1], [100]]),
        row_requests=mx.array([0, 1, 2, 99, 0]),
    )
    assert y[:, 0, 0].tolist() == [1, 0, 0, 0, 0]
    with pytest.raises(ValueError):
        sparse_attention(q, k, k, groups, ends)


def test_means_keep_the_mlx_reduction_order():
    # Integer ramps are exact in any order. Random scores expose a reordered sum.
    mx.random.seed(314)
    x = mx.random.uniform(shape=(32 * 512,))
    expected = [mx.mean(x[i : i + 32]).item() for i in range(0, x.size, 32)]
    assert chunk_means(x).tolist() == expected


def reference_filter(x, p, k):
    # The operations in MLX-LM 0.31.3 apply_top_p followed by apply_top_k.
    order = mx.argsort(x, axis=-1)
    cdf = mx.cumsum(mx.take_along_axis(mx.exp(x), order, axis=-1), axis=-1)
    inverse = mx.put_along_axis(
        mx.zeros_like(order),
        order,
        mx.arange(x.shape[-1], dtype=order.dtype),
        axis=-1,
    )
    x = mx.where(mx.take_along_axis(cdf, inverse, axis=-1) > 1 - p, x, -mx.inf)
    drop = mx.argpartition(-x, kth=k - 1, axis=-1)[..., k:]
    return mx.put_along_axis(x, drop, mx.array(-mx.inf, x.dtype), axis=-1)


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16, mx.float32])
@pytest.mark.parametrize("vocab", [17, 255, 8193, 128256])
def test_filter_resolves_ties_like_mlx_lm(dtype, vocab):
    mx.random.seed(123)
    x = mx.round(mx.random.normal((3, vocab)) * 3).astype(dtype)
    x = x - mx.logsumexp(x, axis=-1, keepdims=True)
    for p, k in [(0.9, 16), (0.5, 1), (0.95, 5), (0.99, 5)]:
        assert mx.array_equal(top_p_top_k(x, p, k), reference_filter(x, p, k)).item()


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16, mx.float32])
@pytest.mark.parametrize("vocab", [65535, 65536, 65537, 65568])
def test_filter_counts_across_words_and_rows(dtype, vocab):
    # Flat, highly concentrated and tied scores with masked gaps. Each row
    # has a different survivor count. Keep a stride of two through the call.
    i = mx.arange(vocab)
    x = mx.stack([
        mx.zeros((vocab,)),
        mx.where(i == 31, 0.0, -mx.inf),
        mx.where(i % 7 == 0, -mx.inf, (i % 5).astype(mx.float32)),
        mx.where(i < 64, 0.0, -mx.inf),
    ]).astype(dtype)
    x = x - mx.logsumexp(x, axis=-1, keepdims=True)
    x = mx.repeat(x, 2, axis=-1).reshape(2, 2, -1)[..., ::2]
    for p, k in [(0.0001, 1), (0.9, 31), (0.99, 32), (0.99, 33)]:
        assert mx.array_equal(top_p_top_k(x, p, k), reference_filter(x, p, k)).item()


def attention_inputs(length, rows=2, dtype=mx.float16):
    mx.random.seed(5)
    q = mx.random.normal((rows, 16, 256), dtype=dtype)
    k, v = [mx.random.normal((1, 2, length, 256), dtype=dtype) for _ in range(2)]
    return q, k, v


def to_pages(x, padding=0):
    # Optional padding after each page makes the page stride differ from its size.
    pages = x[0].transpose(1, 0, 2).reshape(x.shape[2] // 16, -1)
    pages = mx.contiguous(mx.pad(pages, [(0, 0), (0, padding)]))
    return pages[:, : 16 * 2 * 256].reshape(-1, 16, 2, 256)


def test_scale_is_applied():
    q, k, v = attention_inputs(32)
    groups, ends = mx.array([[0, 1, 2, 5]] * 2), mx.array([32, 32])
    default = sparse_attention(q, k, v, groups, ends)
    halved = sparse_attention(q * 0.5, k, v, groups, ends, scale=0.125)
    doubled = sparse_attention(q, k, v, groups, ends, scale=0.125)
    assert mx.allclose(halved, default, atol=2e-3).item()
    assert not mx.allclose(doubled, default, atol=2e-3).item()


@pytest.mark.parametrize("paged", [False, True])
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("end", [15, 16, 17, 20, 32])
@pytest.mark.parametrize("ids", [[0, 2, 5, 7], list(range(8)), list(range(16))])
@pytest.mark.parametrize("splits", [1, 32])
def test_future_groups_are_masked(paged, dtype, end, ids, splits):
    q, k, v = attention_inputs(64, rows=1, dtype=dtype)
    past = [g for g in ids if g < end // 4]
    padded = [-1] * (len(ids) - len(past)) + past
    metadata = {}
    if paged:
        k, v = to_pages(k), to_pages(v)
        metadata = dict(
            block_tables=mx.array([[0, 1, 2, 3]]), row_requests=mx.array([0])
        )
    metadata["splits"] = splits
    result, expected = [
        sparse_attention(q, k, v, mx.array([g]), mx.array([end]), **metadata)
        for g in (ids, padded)
    ]
    assert mx.allclose(result, expected, atol=2e-3).item()


def test_padded_pages_use_their_own_strides():
    q, k, v = attention_inputs(64)
    groups, ends = mx.array([[0, 5, 9, 15]] * 2), mx.array([64, 64])
    paged = sparse_attention(
        q,
        to_pages(k, 256),
        to_pages(v, 512),
        groups,
        ends,
        block_tables=mx.array([[0, 1, 2, 3]]),
        row_requests=mx.array([0, 0]),
    )
    assert mx.array_equal(paged, sparse_attention(q, k, v, groups, ends)).item()


REFERENCE = Path(__file__).parents[1] / "benchmarks/reference"


def upstream_attention(inputs, splits):
    """Run the pinned vllm-metal kernels, in one pass or split and reduced."""
    q = inputs[0]
    rows, partial = q.shape[0], splits > 1
    template = [
        ("T", q.dtype),
        ("D_SIZE", 256),
        ("NUM_Q_HEADS", 16),
        ("GQA_FACTOR", 8),
        ("GROUP", 4),
        ("BLOCK_SIZE", 16),
        ("TOPK_GROUPS", inputs[5].shape[1]),
        ("TILE_KV", 16),
    ]
    first = mx.fast.metal_kernel(
        name=f"test_upstream_{int(partial)}",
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
        output_names=["out", "stats"] if partial else ["out"],
        source=(REFERENCE / "qsa_sparse_attention.metal").read_text(),
        header=f"#define QSA_PARTIAL {int(partial)}\n#include <metal_simdgroup>\n#include <metal_simdgroup_matrix>\nusing namespace metal;\n",
        ensure_row_contiguous=False,
    )
    if not partial:
        return first(
            inputs=inputs,
            template=template,
            grid=(128, rows, 2),
            threadgroup=(128, 1, 1),
            output_shapes=[q.shape],
            output_dtypes=[q.dtype],
        )[0]
    # The upstream split path takes one row per call.
    partials = first(
        inputs=inputs,
        template=template,
        grid=(128 * splits, 1, 2),
        threadgroup=(128, 1, 1),
        output_shapes=[(1, 16, splits, 256), (1, 16, splits, 2)],
        output_dtypes=[mx.float32, mx.float32],
    )
    return mx.fast.metal_kernel(
        name="test_upstream_reduce",
        input_names=["partials", "stats"],
        output_names=["out"],
        source=(REFERENCE / "qsa_sparse_attention_reduce.metal").read_text(),
        header="#include <metal_simdgroup>\nusing namespace metal;\n",
        ensure_row_contiguous=False,
    )(
        inputs=partials,
        template=template[:2],
        grid=(32, 16, 8),
        threadgroup=(32, 1, 1),
        output_shapes=[(1, 16, 256)],
        output_dtypes=[q.dtype],
    )[0]


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("splits", [1, 2, 32])
def test_attention_equals_the_pinned_upstream_kernel(dtype, splits):
    length, slots = 4096, 512
    ends = [1, 15, 63, 64, 1501, 2048, 2051, 4095, 4096]
    rows = len(ends)
    q, k, v = attention_inputs(length, rows, dtype)
    groups = []
    for end in ends:
        count = min(slots, end // 4)
        ids = mx.sort(mx.random.permutation(end // 4)[:count]).tolist() if count else []
        groups.append([-1] * (slots - count) + ids)
    groups, ends = mx.array(groups), mx.array(ends)
    table, requests = mx.arange(length // 16)[None], mx.zeros((rows,), dtype=mx.int32)
    kp, vp, scale = to_pages(k), to_pages(v), mx.array([1 / 16])
    if splits == 1:
        inputs = [q, kp, vp, table, requests, groups, ends, scale]
        expected = upstream_attention(inputs, 1)
    else:
        expected = mx.concatenate(
            [
                upstream_attention(
                    [
                        mx.contiguous(q[i : i + 1]),
                        kp,
                        vp,
                        table,
                        requests[:1],
                        mx.contiguous(groups[i : i + 1]),
                        mx.contiguous(ends[i : i + 1]),
                        scale,
                    ],
                    splits,
                )
                for i in range(rows)
            ]
        )
    linear = sparse_attention(q, k, v, groups, ends, splits=splits)
    paged = sparse_attention(
        q,
        kp,
        vp,
        groups,
        ends,
        block_tables=table,
        row_requests=requests,
        splits=splits,
    )
    assert mx.array_equal(linear, expected).item()
    assert mx.array_equal(paged, expected).item()


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("splits", [1, 2])
def test_busy_threadgroups_do_not_race(dtype, splits):
    # One row repeated many times loads the GPU enough to expose score reuse
    # between SIMD groups. Small batches do not.
    length, rows = 4096, 512
    q, k, v = attention_inputs(length, 1, dtype)
    groups = mx.sort(mx.random.permutation(length // 4)[:512])[None].astype(mx.int32)
    ends, scale = mx.array([length]), mx.array([1 / 16])
    table, request = mx.arange(length // 16)[None], mx.array([0])
    expected = upstream_attention(
        [q, to_pages(k), to_pages(v), table, request, groups, ends, scale], splits
    )
    q, groups, ends = [mx.repeat(x, rows, axis=0) for x in (q, groups, ends)]
    for _ in range(8):
        result = sparse_attention(q, k, v, groups, ends, splits=splits)
        assert mx.array_equal(result, mx.broadcast_to(expected, q.shape)).item()


def test_staging_barriers_stay_in_place():
    # Maintenance guard. Outputs did not change on the M5 Max without these
    # barriers, but Metal requires them, so check the shader text instead.
    code = re.sub(r"//.*|/\*.*?\*/", "", source("qsa_group4"))
    code = re.sub(r"\s+", "", code)
    barrier = "simdgroup_barrier(mem_flags::mem_threadgroup);"
    assert "if(tile==first)continue;" + barrier + "vec2FSreg[TK];" in code
    assert "}" + barrier + "}#ifPARTIAL" in code


@pytest.mark.parametrize("splits", [2, 7, 16, 32])
@pytest.mark.parametrize("end", [0, 3, 17, 61, 64])
def test_splits_agree_with_one_pass(splits, end):
    q, k, v = attention_inputs(64)
    ids = list(range(end // 4))[-8:]
    groups = mx.array([[-1] * (8 - len(ids)) + ids, list(range(8, 16))])
    ends = mx.array([end, 65])  # The second end is past the cache and yields zeros.
    result, expected = [
        sparse_attention(q, k, v, groups, ends, splits=s) for s in (splits, 1)
    ]
    assert mx.allclose(result, expected, atol=2e-3).item()
    assert not mx.any(result[1]).item()


@pytest.mark.parametrize("splits", [0, 33, 2.0, True])
def test_bad_splits(splits):
    q, k, v = attention_inputs(32)
    groups, ends = mx.array([[0, 1, 2, 5]] * 2), mx.array([32, 32])
    with pytest.raises(ValueError):
        sparse_attention(q, k, v, groups, ends, splits=splits)
