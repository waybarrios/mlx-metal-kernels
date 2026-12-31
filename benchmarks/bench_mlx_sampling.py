# SPDX-License-Identifier: Apache-2.0
"""Compare MLX-LM's top-p then top-k sampler with a single-sort Metal variant.

Run with a local MLX model directory. This benchmark does not change server
defaults. It checks filtered scores and full token sequences before reporting.
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx_lm
from mlx_lm import load
from mlx_lm.generate import generate_step
from mlx_lm.sample_utils import (
    apply_top_k,
    apply_top_p,
    categorical_sampling,
    make_sampler,
)

from mlx_metal_kernels import top_p_top_k as fused


def verify():
    mx.random.seed(123)
    cases = 0
    for vocab in [17, 255, 512, 8193, 128256, 151936]:
        for dtype in (mx.float32, mx.bfloat16, mx.float16):
            for mode in ["random", "ties", "flat", "masked"]:
                x = mx.random.normal((3, vocab)) * 3
                if mode == "ties":
                    x = mx.round(x)
                if mode == "flat":
                    x = mx.zeros_like(x)
                if mode == "masked":
                    x = mx.where(mx.arange(vocab) % 7 == 0, x, -mx.inf)
                x = x.astype(dtype)
                x = x - mx.logsumexp(x, axis=-1, keepdims=True)
                for p, k in [(0.9, 20), (0.5, 1), (0.95, 50), (0.01, 32), (0.99, 5)]:
                    k = min(k, vocab - 1)
                    ref = apply_top_k(apply_top_p(x, p), k)
                    if not mx.array_equal(ref, fused(x, p, k)).item():
                        raise AssertionError((vocab, dtype, mode, p, k))
                    cases += 1
    return cases


def decode(model, prompt, sampler, length, seed):
    mx.random.seed(seed)
    gen = generate_step(prompt, model, max_tokens=length + 1, sampler=sampler)
    first = next(gen)[0]
    mx.synchronize()
    start = time.perf_counter()
    tokens = [next(gen)[0] for _ in range(length)]
    mx.synchronize()
    elapsed = time.perf_counter() - start
    gen.close()
    return [first, *tokens], length / elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--pairs", type=int, default=10)
    parser.add_argument("--tokens", type=int, default=128)
    args = parser.parse_args()
    cases = verify()
    model, tokenizer = load(args.model.resolve(strict=True))
    p, k, temp = 0.9, 20, 0.7
    samplers = {
        "baseline": make_sampler(temp, top_p=p, top_k=k),
        "metal": lambda x: categorical_sampling(fused(x, p, k), temp),
    }
    prompts = [
        mx.array(tokenizer.encode(text))
        for text in (
            "Write a Python program that counts prime numbers up to a given limit. Explain each step in simple terms.",
            "Describe a long train journey through the mountains in winter.",
        )
    ]
    for sampler in samplers.values():
        decode(model, prompts[0], sampler, 16, 7)
    runs = []
    for i in range(args.pairs):
        order = ["baseline", "metal"] if i % 2 == 0 else ["metal", "baseline"]
        outputs = {}
        result = {}
        for name in order:
            outputs[name], result[name] = decode(
                model, prompts[(i // 2) % 2], samplers[name], args.tokens, 100 + i
            )
        if outputs["baseline"] != outputs["metal"]:
            raise AssertionError(f"Different generated tokens for seed {100+i}")
        print(i, result, file=sys.stderr, flush=True)
        runs.append(result)
    medians = {key: statistics.median(row[key] for row in runs) for key in samplers}
    print(
        json.dumps(
            {
                "model": args.model.name,
                "device": mx.device_info()["device_name"],
                "mlx": mx.__version__,
                "mlx_lm": mlx_lm.__version__,
                "cases": cases,
                "top_p": p,
                "top_k": k,
                "temperature": temp,
                "tokens": args.tokens,
                "median_tps": medians,
                "runs": runs,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
