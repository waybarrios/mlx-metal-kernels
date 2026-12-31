# SPDX-License-Identifier: Apache-2.0
from functools import lru_cache

import mlx.core as mx

from ._source import source


@lru_cache(maxsize=1)
def _quad_kernel():
    # Match the reduction grouping observed in MLX 0.32.5 reduce_all.h.
    # A plain sum over 32 lanes changes the scores of some near-tied chunks.
    return mx.fast.metal_kernel(
        name="select_mean32_quad",
        input_names=["x"],
        output_names=["score"],
        source=source("chunk_means"),
    )


def chunk_means(x, chunk_size=32):
    """Average non-overlapping chunks of a 1D floating array, including the tail.

    Return a lazy MLX array. Float32 chunks of 32 use the specialized Metal
    reduction. Other shapes, dtypes and devices use standard MLX reductions.
    """
    if type(chunk_size) is not int or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    if x.ndim != 1 or x.dtype not in (mx.float16, mx.bfloat16, mx.float32):
        raise ValueError("Expected a one-dimensional floating-point array")
    if not x.size:
        return x
    n, tail = divmod(x.size, chunk_size)
    if not n:
        return mx.mean(x, keepdims=True)
    if (
        chunk_size != 32
        or x.size >= 2**32
        or x.dtype != mx.float32
        or mx.default_device() != mx.gpu
        or not mx.metal.is_available()
    ):
        result = mx.mean(x[: n * chunk_size].reshape(n, chunk_size), axis=1)
    else:
        result = _quad_kernel()(
            inputs=[x],
            output_shapes=[(n,)],
            output_dtypes=[mx.float32],
            grid=(n * 32, 1, 1),
            threadgroup=(128, 1, 1),
        )[0]
    if tail:
        result = mx.concatenate([result, mx.mean(x[n * chunk_size :], keepdims=True)])
    return result
