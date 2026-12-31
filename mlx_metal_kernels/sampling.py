# SPDX-License-Identifier: Apache-2.0
from functools import lru_cache

import mlx.core as mx

from ._source import require_metal, source


@lru_cache
def _mask_kernel():
    return mx.fast.metal_kernel(
        name="nucleus_pack_mask",
        input_names=["cdf", "threshold"],
        output_names=["bits", "sizes"],
        source=source("nucleus_pack_mask"),
    )


@lru_cache
def _kernel(packed):
    return mx.fast.metal_kernel(
        name="nucleus_topk_scatter" + ("_packed" if packed else ""),
        input_names=["logp", "idx", "counts"] + (["bits"] if packed else []),
        output_names=["out"],
        header=f"#define PACKED_MASK {int(packed)}\n",
        source=source("top_p_top_k"),
    )


def top_p_top_k(logp, top_p, top_k):
    """Keep MLX's inclusive CDF and count survivors before resolving ties.

    Low-precision prefix sums can cross the threshold multiple times. Counting
    the actual surviving entries avoids assuming that they form a suffix.
    The kernel assumes ascending argsort keeps ties in token index order, as
    observed on the tested MLX release. Check parity again on any new device.
    """
    require_metal()
    p, k = top_p, top_k
    if (
        logp.ndim == 0
        or logp.size == 0
        or logp.dtype not in (mx.float16, mx.bfloat16, mx.float32)
    ):
        raise ValueError("Expected nonempty floating-point log probabilities")
    if type(k) is not int:
        raise TypeError("top_k must be an integer")
    vocab = logp.shape[-1]
    if not (0 < p < 1 and 0 < k < vocab) or logp.size >= 2**31:
        raise ValueError("Expected 0 < top_p < 1 and 0 < top_k < vocabulary")
    order = mx.argsort(logp, axis=-1)
    probs = mx.take_along_axis(mx.exp(logp), order, axis=-1)
    cdf = mx.cumsum(probs, axis=-1)
    packed = type(p) is float and vocab >= 65536 and vocab % 32 == 0
    if packed:
        # Prefix-sum one population count per complete SIMD group.
        shape = (*logp.shape[:-1], vocab // 32)
        bits, sizes = _mask_kernel()(
            inputs=[cdf, mx.array(1 - p, dtype=logp.dtype)],
            grid=(logp.size, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[shape, shape],
            output_dtypes=[mx.uint32, mx.uint32],
        )
        inputs = [logp, order, mx.cumsum(sizes, axis=-1), bits]
    else:
        counts = mx.cumsum((cdf > 1 - p).astype(mx.uint32), axis=-1)
        inputs = [logp, order, counts]
    return _kernel(packed)(
        inputs=inputs,
        template=[("V", vocab), ("K", k), ("T", logp.dtype)],
        grid=(logp.size, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[logp.shape],
        output_dtypes=[logp.dtype],
    )[0]
