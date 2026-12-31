# SPDX-License-Identifier: Apache-2.0
"""Compare per-chunk synchronization with one Metal reduction on MLX."""

import argparse
from statistics import median
from time import perf_counter

import mlx.core as mx

from mlx_metal_kernels import chunk_means


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lengths", type=int, nargs="+", default=[131072, 260096])
    parser.add_argument("--rounds", type=int, default=5)
    args = parser.parse_args()
    mx.random.seed(314)
    methods = {
        "loop": lambda x: [mx.mean(x[i : i + 32]).item() for i in range(0, x.size, 32)],
        "metal": lambda x: chunk_means(x).tolist(),
    }
    for n in args.lengths:
        timings = {name: [] for name in methods}
        for i in range(args.rounds + 1):
            x = mx.random.uniform(shape=(n,))
            mx.eval(x)
            outputs = {}
            for name in list(methods)[:: 1 if i % 2 else -1]:
                start = perf_counter()
                outputs[name] = methods[name](x)
                if i:
                    timings[name].append((perf_counter() - start) * 1000)
            if outputs["loop"] != outputs["metal"]:
                raise AssertionError(f"Mismatch at length {n}")
        print(n, {name: round(median(ms), 3) for name, ms in timings.items()}, "ms")


if __name__ == "__main__":
    main()
