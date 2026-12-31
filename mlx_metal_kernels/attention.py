# SPDX-License-Identifier: Apache-2.0
"""Inference-only sparse attention with four-token groups."""

from functools import lru_cache

import mlx.core as mx

from ._source import require_metal, source


@lru_cache(maxsize=4)
def _kernel(linear, partial):
    names = ["queries", "k_cache", "v_cache"]
    if not linear:
        names += ["block_tables", "row_requests"]
    return mx.fast.metal_kernel(
        name="mlx_group4_sliced_"
        + ("linear" if linear else "paged")
        + ("_split" if partial else ""),
        input_names=names + ["selected_groups", "query_ends", "scale"],
        output_names=["partials", "stats"] if partial else ["out"],
        header=f"#define LINEAR_KV {int(linear)}\n#define PARTIAL {int(partial)}\n#include <metal_simdgroup>\n#include <metal_simdgroup_matrix>\nusing namespace metal;\n",
        source=source("qsa_group4"),
        ensure_row_contiguous=False,
    )


@lru_cache(maxsize=1)
def _merge_kernel():
    return mx.fast.metal_kernel(
        name="mlx_group4_merge",
        input_names=["partials", "stats"],
        output_names=["out"],
        header="#include <metal_simdgroup>\nusing namespace metal;\n",
        source=source("qsa_merge"),
    )


def sparse_attention(
    queries,
    keys,
    values,
    groups,
    ends,
    *,
    block_tables=None,
    row_requests=None,
    scale=0.0625,
    splits=1,
):
    """Attend to selected groups of four keys and the incomplete causal tail.

    Queries and output are [rows, 16, 256]. K/V are [1, 2, length, 256]
    or [pages, 16, 2, 256] with an int32 [requests, pages_per_request]
    block table and int32 [rows] request IDs. Use FP16 or BF16 throughout.

    Pass sorted unique int32 group IDs [rows, slots] with -1 left padding,
    slots a positive multiple of four. Ends are int32 exclusive token
    positions [rows]. Each row includes at most the final three open tokens.
    Invalid pages or groups are masked. Invalid ends or requests yield zeros.

    Set splits=32 for decode, up to about 16 rows with 512 groups each. It
    spreads each row over that many threadgroups and merges FP32 partials.
    This cuts latency but needs about 0.5 MiB per row, and rounding can differ
    from splits=1. Rows with few groups leave most splits idle. Keep the
    default for larger prefill batches.
    """
    require_metal()
    if type(splits) is not int or not 1 <= splits <= 32:
        raise ValueError("splits must be an integer from 1 to 32")
    if queries.ndim != 3 or queries.shape[1:] != (16, 256) or not queries.size:
        raise ValueError("Expected queries shaped [rows, 16, 256]")
    rows = queries.shape[0]
    if (
        queries.dtype not in (mx.float16, mx.bfloat16)
        or queries.dtype != keys.dtype
        or keys.dtype != values.dtype
    ):
        raise ValueError("Queries, keys and values must share an FP16 or BF16 dtype")
    if keys.ndim != 4 or not keys.size or values.shape != keys.shape:
        raise ValueError("Expected matching nonempty four-dimensional keys and values")
    if (
        groups.ndim != 2
        or groups.shape[0] != rows
        or not groups.size
        or groups.shape[1] % 4
        or groups.shape[1] >= 2**29
        or ends.shape != (rows,)
    ):
        raise ValueError("Expected groups [rows, 4*n] and ends [rows]")
    if groups.dtype != mx.int32 or ends.dtype != mx.int32:
        raise ValueError("Group IDs and exclusive ends must be int32")
    linear = block_tables is None
    inputs = [mx.contiguous(queries), keys, values]
    if linear:
        if row_requests is not None or keys.shape[:2] != (1, 2) or keys.shape[3] != 256:
            raise ValueError(
                "Expected linear keys [1, 2, length, 256] and no page metadata"
            )
    else:
        if (
            keys.shape[1:] != (16, 2, 256)
            or block_tables.ndim != 2
            or not block_tables.size
            or row_requests is None
            or row_requests.shape != (rows,)
        ):
            raise ValueError(
                "Expected paged keys [pages, 16, 2, 256], block tables and row requests"
            )
        if block_tables.dtype != mx.int32 or row_requests.dtype != mx.int32:
            raise ValueError("Page metadata must be int32")
        inputs.extend([mx.contiguous(block_tables), mx.contiguous(row_requests)])
    inputs.extend(
        [
            mx.contiguous(groups),
            mx.contiguous(ends),
            mx.array([scale], dtype=mx.float32),
        ]
    )
    template = [
        ("T", queries.dtype),
        ("NUM_Q_HEADS", 16),
        ("D_SIZE", 256),
        ("GQA_FACTOR", 8),
        ("BLOCK_SIZE", 16),
        ("TILE_KV", 16),
        ("GROUP", 4),
        ("TOPK_GROUPS", groups.shape[1]),
        ("SPLITS", splits),
    ]
    if splits == 1:
        return _kernel(linear, False)(
            inputs=inputs,
            template=template,
            grid=(128, rows, 2),
            threadgroup=(128, 1, 1),
            output_shapes=[queries.shape],
            output_dtypes=[queries.dtype],
        )[0]
    partials = _kernel(linear, True)(
        inputs=inputs,
        template=template,
        grid=(128 * splits, rows, 2),
        threadgroup=(128, 1, 1),
        output_shapes=[(rows, 16, splits, 256), (rows, 16, splits, 2)],
        output_dtypes=[mx.float32, mx.float32],
    )
    return _merge_kernel()(
        inputs=partials,
        template=[("T", queries.dtype), ("D_SIZE", 256), ("SPLITS", splits)],
        grid=(32, rows * 16, 8),
        threadgroup=(32, 1, 1),
        output_shapes=[queries.shape],
        output_dtypes=[queries.dtype],
    )[0]
