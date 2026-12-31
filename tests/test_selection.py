# SPDX-License-Identifier: Apache-2.0
import math

import mlx.core as mx
import pytest

from mlx_metal_kernels import select_groups, sparse_attention
from mlx_metal_kernels.selection import _select


def reference(products, counts):
    """MLX-VLM 0.8.1: qwen4_exp/language.py 1003 to 1032 and the sort in qsa_kernel.py 307."""
    scores = mx.sum(mx.maximum(products, 0), axis=1) / math.sqrt(128)
    groups = scores.shape[-1]
    scores = mx.where(mx.arange(groups) < counts[None, :, None], scores, -mx.inf)
    if groups < 512:
        scores = mx.pad(scores, [(0, 0), (0, 0), (0, 512 - groups)], constant_values=-mx.inf)
    ids = mx.argpartition(scores, kth=-512, axis=-1)[0, :, -512:].astype(mx.int32)
    return mx.sort(mx.where(ids < counts[:, None], ids, -1), axis=-1)


def check(products, counts):
    ids, path = _select(products, counts)
    assert mx.array_equal(ids, reference(products, counts)).item()
    return set(path.tolist())


def tails(groups):
    return mx.array(
        [0, 1, groups // 2, groups - 1, groups] + [min(n, groups) for n in (511, 512, 513, 1536, 1537)],
        dtype=mx.int32,
    )


@pytest.mark.parametrize("groups", [1, 31, 33, 511, 512, 513, 1536, 1537, 8704, 65536])
def test_ties_tails_and_signs(groups):
    mx.random.seed(groups)
    counts = tails(groups)
    x = mx.random.normal((1, 4, counts.size, groups)) * 5
    for products in (
        x,
        mx.round(x),
        mx.round(x / 6),
        mx.ones_like(x),
        -mx.abs(x) - 1,
        -mx.zeros_like(x),
        mx.where(mx.random.uniform(shape=x.shape) < 0.002, x, -1.0),
        mx.abs(x) * 1e-30,
        mx.broadcast_to(mx.arange(groups) * 1.0, x.shape),
    ):
        check(products, counts)


def test_every_path_is_exact():
    groups, counts = 8704, mx.array([8704, 8704, 8703, 6000], dtype=mx.int32)
    mx.random.seed(7)
    noise = mx.random.uniform(shape=(1, 4, 4, groups))
    sampled = mx.stack([mx.zeros((groups,)).at[mx.arange(1536) * c // 1536].add(1) > 0 for c in counts.tolist()])
    assert check(noise, counts) == {0}
    assert check(mx.where(mx.arange(groups) % 50 == 0, noise, -1.0), counts) == {1}
    assert check(mx.where(sampled, noise, noise + 1), counts) == {2}  # Too many candidates.
    assert check(mx.where(sampled, noise + 1, noise), counts) == {2}  # Too few candidates.
    assert check(noise, mx.array([0, 1, 511, 512], dtype=mx.int32)) == {3}


def test_cutoff_rounding():
    # 511 larger scores, then two contenders. ID 0 has the larger raw score.
    # Only one FP32 step separates them. After division some pairs tie.
    lo = mx.array([1.5, 1.500000238418579], dtype=mx.float32)
    contested = mx.stack([lo + 2**-23, lo], axis=-1)
    first = mx.concatenate([contested, mx.full((2, 511), 2.0)], axis=-1)
    p = mx.concatenate([first[None, None], mx.zeros((1, 3, 2, 513))], axis=1)
    c = mx.full((2,), 513, dtype=mx.int32)
    truth = reference(p, c)
    got, _ = _select(p, c)
    assert mx.array_equal(got, truth).item(), (got[:, 0].tolist(), truth[:, 0].tolist())


def test_near_tied_head_sums():
    mx.random.seed(17)
    a = mx.random.uniform(shape=(1, 4, 32, 1537))
    near = mx.round(a * 8) * 2**-23 + 1
    check(near, mx.full((32,), 1537, dtype=mx.int32))


def test_counts_stride_offset_and_mixed_types():
    mx.random.seed(16)
    q = mx.random.normal((1, 4, 4, 128)).astype(mx.float16)
    k = mx.random.normal((1, 1, 2052, 128)).astype(mx.bfloat16)
    c = mx.array([0, 1599, 1, 540, 2, 2052, 3, 1537], dtype=mx.int32)[1::2]
    expected = reference(q.astype(mx.float32) @ k.astype(mx.float32).swapaxes(2, 3), c)
    assert mx.array_equal(select_groups(q, k, c), expected).item()


def test_cap_boundary():
    g = 2048
    for n in (511, 512, 513, 1535, 1536, 1537):
        products = mx.broadcast_to((mx.arange(g) < n).astype(mx.float32), (1, 4, 1, g))
        check(products, mx.array([g], dtype=mx.int32))


@pytest.mark.parametrize("groups", [600, 1500, 8704])
def test_busy_threadgroups_do_not_race(groups):
    mx.random.seed(11)
    counts = mx.full((2048,), groups, dtype=mx.int32)
    one = mx.round(mx.random.normal((1, 4, 1, groups)) * 40)
    ids, _ = _select(mx.contiguous(mx.broadcast_to(one, (1, 4, 2048, groups))), counts)
    assert mx.all(ids == reference(one, counts[:1])).item()


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16, mx.float32])
@pytest.mark.parametrize("strided", [True, False])
def test_queries_and_keys(dtype, strided):
    mx.random.seed(3)
    step = 2 if strided else 1
    q = mx.random.normal((1, 4, 24, 128 * step)).astype(dtype)[..., ::step]
    k = mx.random.normal((1, 1, 3000 * step, 128)).astype(dtype)[:, :, ::step]
    counts = mx.arange(24 * step, dtype=mx.int32)[::step] * 130 // step
    products = q.astype(mx.float32) @ k.astype(mx.float32).swapaxes(2, 3)
    ids = select_groups(q, k, counts)
    assert ids.dtype == mx.int32
    assert mx.array_equal(ids, reference(products, counts)).item()


def test_counts_are_clamped():
    q, k = mx.ones((1, 4, 2, 128)), mx.ones((1, 1, 600, 128))
    ids = select_groups(q, k, mx.array([-5, 900], dtype=mx.int32))
    assert mx.all(ids[0] == -1).item()
    assert ids[1].tolist() == list(range(88, 600))


def test_result_feeds_sparse_attention():
    mx.random.seed(5)
    length, rows = 4099, 3
    q, k, v = [mx.random.normal(s).astype(mx.float16) for s in ((rows, 16, 256), (1, 2, length, 256), (1, 2, length, 256))]
    ends = mx.array([length, 2050, 7], dtype=mx.int32)
    groups = select_groups(mx.random.normal((1, 4, rows, 128)), mx.random.normal((1, 1, length // 4, 128)), ends // 4)
    out = sparse_attention(q, k, v, groups, ends)
    assert out.shape == (rows, 16, 256) and mx.all(mx.isfinite(out)).item()


@pytest.mark.parametrize(
    "change",
    [
        dict(q=mx.zeros((1, 4, 2, 64)), k=mx.zeros((1, 1, 9, 64))),
        dict(q=mx.zeros((2, 4, 2, 128))),
        dict(q=mx.zeros((1, 4, 0, 128)), c=mx.zeros((0,), dtype=mx.int32)),
        dict(q=mx.zeros((1, 4, 2, 128), dtype=mx.int32)),
        dict(k=mx.zeros((1, 2, 9, 128))),
        dict(k=mx.zeros((1, 1, 0, 128))),
        dict(k=mx.zeros((1, 1, 65537, 128))),
        dict(c=mx.zeros((3,), dtype=mx.int32)),
        dict(c=mx.zeros((2,), dtype=mx.uint32)),
    ],
)
def test_bad_inputs(change):
    args = dict(q=mx.zeros((1, 4, 2, 128)), k=mx.zeros((1, 1, 9, 128)), c=mx.zeros((2,), dtype=mx.int32)) | change
    with pytest.raises(ValueError):
        select_groups(args["q"], args["k"], args["c"])
