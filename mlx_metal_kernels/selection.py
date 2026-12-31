# SPDX-License-Identifier: Apache-2.0
"""Inference-only choice of the groups that sparse attention reads."""

from functools import lru_cache

import mlx.core as mx

from ._source import require_metal, source


@lru_cache(maxsize=1)
def _kernel():
    return mx.fast.metal_kernel(
        name="mlx_group_select",
        input_names=["products", "counts"],
        output_names=["ids", "path"],
        header="#include <metal_simdgroup>\n#include <metal_atomic>\nusing namespace metal;\n",
        source=source("qsa_select"),
    )


def _select(products, counts):
    rows, groups = products.shape[2:]
    return _kernel()(
        inputs=[products, counts],
        template=[("G", groups)],
        grid=(256, rows, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, 512), (rows,)],
        output_dtypes=[mx.int32, mx.int32],
    )


def select_groups(queries, keys, counts):
    """Pick the 512 best groups per row, as Qwen4 sparse attention does.

    Queries are [1, 4, rows, 128] after rotary encoding, pooled group keys
    [1, 1, groups, 128] with at most 65,536 groups. Both use FP16, BF16 or
    FP32. Counts are int32 [rows], the number of complete groups each row may
    see. Counts outside [0, groups] are clamped.

    A score is the FP32 dot product per head, clamped at zero, summed over
    the four heads and divided by sqrt(128). Equal scores at the cut keep the
    higher IDs. Returns ascending int32 IDs [rows, 512] with -1 left padding,
    ready for sparse_attention. Scores must be finite.

    The dot products need 16 bytes per row and group until the result is
    evaluated. To use less memory, pass fewer rows and evaluate each result.
    """
    require_metal()
    if (
        queries.ndim != 4
        or queries.shape[:2] != (1, 4)
        or queries.shape[3] != 128
        or not queries.size
    ):
        raise ValueError("Expected queries shaped [1, 4, rows, 128]")
    if (
        keys.ndim != 4
        or keys.shape[:2] != (1, 1)
        or keys.shape[3] != 128
        or not 1 <= keys.shape[2] <= 65536
    ):
        raise ValueError("Expected keys [1, 1, groups, 128] with 1 to 65,536 groups")
    floating = (mx.float16, mx.bfloat16, mx.float32)
    if queries.dtype not in floating or keys.dtype not in floating:
        raise ValueError("Queries and keys must be FP16, BF16 or FP32")
    if counts.shape != queries.shape[2:3] or counts.dtype != mx.int32:
        raise ValueError("Expected int32 counts [rows]")
    products = queries.astype(mx.float32) @ keys.astype(mx.float32).swapaxes(2, 3)
    return _select(products, counts)[0]
