# SPDX-License-Identifier: Apache-2.0
"""Time Qwen4 group selection from synthetic BF16 inputs to sorted group IDs.

Run python -m benchmarks.bench_select from the checkout. Only MLX is required.
Each length includes the final query rows. No attention or cache updates are timed.
"""

import argparse
import math
import statistics
import time

import mlx.core as mx

from mlx_metal_kernels import select_groups


def reference(q, k, counts):
    """MLX-VLM 0.8.1 Qwen4ExpQSAIndexer plus the sort at attention entry."""
    products = q.astype(mx.float32) @ k.astype(mx.float32).swapaxes(2, 3)
    scores = mx.sum(mx.maximum(products, 0), axis=1) / math.sqrt(128)
    groups = k.shape[2]
    scores = mx.where(mx.arange(groups) < counts[:, None], scores, -mx.inf)
    if groups < 512:
        scores = mx.pad(scores, [(0, 0), (0, 0), (0, 512 - groups)], constant_values=-mx.inf)
    ids = mx.argpartition(scores, kth=-512, axis=-1)[0, :, -512:].astype(mx.int32)
    return mx.sort(mx.where(ids < counts[:, None], ids, -1), axis=-1)


def benchmark(length, rows, rounds):
    q = mx.random.normal((1, 4, rows, 128), dtype=mx.bfloat16)
    k = mx.random.normal((1, 1, length // 4, 128), dtype=mx.bfloat16)
    counts = mx.arange(length - rows + 1, length + 1, dtype=mx.int32) // 4
    mx.eval(q, k, counts)
    inputs = q, k, counts
    if not mx.array_equal(reference(*inputs), select_groups(*inputs)).item():
        raise RuntimeError(f"Group IDs differ at {length} tokens")

    methods = (reference, select_groups)
    for method in methods:
        for _ in range(3):
            mx.eval(method(*inputs))
    times = {method: [] for method in methods}
    for i in range(rounds):
        for method in methods if i % 2 == 0 else methods[::-1]:
            mx.synchronize()
            start = time.perf_counter()
            mx.eval(method(*inputs))
            times[method].append(1000 * (time.perf_counter() - start))
    return tuple(statistics.median(times[method]) for method in methods)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lengths", type=int, nargs="+", default=[32768, 131072])
    parser.add_argument("--rows", type=int, default=2048)
    parser.add_argument("--rounds", type=int, default=12, help="Even number of paired rounds")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.rounds < 2 or args.rounds % 2:
        parser.error("--rounds must be even and at least 2")
    if not all(4 <= n <= 262144 and 1 <= args.rows <= n for n in args.lengths):
        parser.error("Use lengths from 4 to 262144 and a positive row count within each length")

    mx.random.seed(args.seed)
    print(f"MLX {mx.__version__}, BF16, {args.rows} rows, {args.rounds} paired rounds")
    print("tokens   argpartition ms   select_groups ms   speedup   IDs")
    for length in args.lengths:
        base, ours = benchmark(length, args.rows, args.rounds)
        print(
            f"{length:6d}   {base:15.3f}   {ours:16.3f}   {base / ours:6.2f}x   exact", flush=True
        )


if __name__ == "__main__":
    main()
