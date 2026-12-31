# SPDX-License-Identifier: Apache-2.0
"""Time the last 2,048-token Qwen4 prefill step at each requested length.

Run from the checkout with the bench extra and a local MLX Qwen4-35B-A3B
checkpoint. The 8-bit model needs about 57 GiB for weights alone. The
benchmark uses MLX-VLM 0.8.1 internals and changes them only within this
process. Timings exclude cache cloning, final logits and token generation.
"""

import argparse
import copy
import math
import statistics
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx
from mlx_vlm import utils
from mlx_vlm.models.qwen4_exp import language, qsa_kernel
from tokenizers import Tokenizer

from mlx_metal_kernels import select_groups, sparse_attention

STEP = 2048
VARIANTS = ("stock", "selection", "both")
# Each variant occupies each position once per half, with all six orders overall.
ORDERS = ((0, 1, 2), (1, 2, 0), (2, 0, 1), (0, 2, 1), (1, 0, 2), (2, 1, 0))


def load_model(path):
    config = utils.load_config(path)
    if config["model_type"] not in ("qwen4_moe", "qwen4_exp"):
        raise ValueError("Expected a Qwen4 MoE or Qwen4 experimental checkpoint")
    # This MLX-VLM release calls the Qwen4 MoE architecture qwen4_exp.
    config["model_type"] = "qwen4_exp"
    config["text_config"]["model_type"] = "qwen4_exp_text"
    if "vision_config" in config:
        config["vision_config"]["model_type"] = "qwen4_exp_vision"
    # Read native MLX weights directly. Avoid the loader's in-place dtype fallback.
    with (
        patch.object(utils, "load_config", return_value=config),
        patch.object(utils, "_load_safetensors", mx.load),
    ):
        model = utils.load_model(path, lazy=True, strict=True).language_model
    mx.eval(model.parameters())
    return model


def inventory(path, total):
    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    text = "Read the following inventory.\n" + "".join(
        f"Record {i}: bin {i % 37}, quantity {(i * 19) % 101}, item {i % 23}.\n"
        for i in range(16384)
    )
    ids = tokenizer.encode(text).ids
    if len(ids) < total:
        raise ValueError(f"Inventory produced only {len(ids)} tokens")
    return mx.array(ids[:total])[None]


@contextmanager
def variant(name):
    indexer = language.Qwen4ExpQSAIndexer
    original = indexer.select_from_projected
    calls = {"selection": 0, "attention": 0}

    def select(self, qk, cache, position_ids):
        batch, rows, _ = qk.shape
        if batch != 1 or self.block_topk != 512 or self.compress_ratio != 4:
            raise ValueError("Expected one sequence and 512 groups of four tokens")
        if position_ids is None:
            position_ids = self._default_position_ids(batch, cache.offset, rows)
        q = qk.reshape(batch, rows, self.n_heads + self.kv_heads, self.head_dim)
        q = self.q_layernorm(q[:, :, : self.n_heads]).transpose(0, 2, 1, 3)
        q = self._apply_rope(q, position_ids)
        # Keep the model's cache update. Replacing the lazy IDs discards the
        # original scoring graph before MLX evaluates it.
        result = original(self, qk, cache, position_ids)
        if not result.zero_padding:
            raise ValueError("This benchmark requires unpadded inputs")
        counts = result.complete_counts.squeeze(0).astype(mx.int32)
        result.selected_blocks = select_groups(q, cache.index_block_keys, counts)[None]
        calls["selection"] += 1
        return result

    def attend(q, k, v, groups, ends, *, scale, block_size, _plan=None):
        if block_size != 4 or q.shape[0] != 1:
            raise ValueError("Expected one sequence with four-token groups")
        calls["attention"] += 1
        output = sparse_attention(
            q.squeeze(0).swapaxes(0, 1),
            k,
            v,
            groups.squeeze(0),
            ends.squeeze(0).astype(mx.int32),
            scale=scale,
        )
        return output.swapaxes(0, 1)[None]

    with ExitStack() as stack:
        if name in ("selection", "both"):
            stack.enter_context(patch.object(indexer, "select_from_projected", select))
        if name == "both":
            stack.enter_context(patch.object(qsa_kernel, "qsa_sparse_attention", attend))
        yield calls


def measure(model, tokens, prefix):
    layers = sum(isinstance(c, language.QSAKVCache) for c in prefix)
    if not layers:
        raise ValueError("The loaded model has no Qwen4 sparse attention layers")

    def step(name, check=False):
        with variant(name) as calls:
            cache = copy.deepcopy(prefix)
            mx.eval([c.state for c in cache])
            mx.synchronize()
            start = time.perf_counter()
            result = model(tokens, cache=cache, skip_logits=not check)
            mx.eval([c.state for c in cache])
            elapsed = 1000 * (time.perf_counter() - start)
            expected = {
                "selection": layers if name != "stock" else 0,
                "attention": layers if name == "both" else 0,
            }
            if calls != expected:
                raise RuntimeError(f"{name} dispatched {calls}, expected {expected}")
            if check:
                logits = result.logits[:, -1].astype(mx.float32)
                mx.eval(logits)
                return logits
            return elapsed

    for name in VARIANTS:
        step(name)
    stock, selection, both = (step(name, check=True) for name in VARIANTS)
    if not mx.array_equal(stock, selection).item():
        raise RuntimeError("Selection changed the last-token logits")
    diff = mx.max(mx.abs(stock - both)).item()
    if not math.isfinite(diff):
        raise RuntimeError("Nonfinite logits in the attention comparison")
    same_top = mx.argmax(stock).item() == mx.argmax(both).item()
    print(f"Selection logits exact. Both max logit difference {diff:g}, same top token {same_top}")

    times = {name: [] for name in VARIANTS}
    for order in (ORDERS[0], ORDERS[-1]):
        for i in order:
            step(VARIANTS[i])
    for order in ORDERS:
        for i in order:
            name = VARIANTS[i]
            times[name].append(step(name))
    print("variant       geomean ms   tokens/s   vs stock   half 1   half 2")
    for name, values in times.items():
        mean = statistics.geometric_mean(values)
        gaps = []
        for part in (slice(None), slice(3), slice(3, None)):
            baseline = statistics.geometric_mean(times["stock"][part])
            gaps.append(100 * (statistics.geometric_mean(values[part]) / baseline - 1))
        print(
            f"{name:12} {mean:11.1f} {STEP * 1000 / mean:10.0f} "
            f"{gaps[0]:+9.1f}% {gaps[1]:+7.1f}% {gaps[2]:+7.1f}%",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Local MLX model directory")
    parser.add_argument(
        "--lengths",
        type=int,
        nargs="+",
        default=[32768],
        help="Final token counts, multiples of 2048 up to 262144",
    )
    args = parser.parse_args()
    if not all(STEP <= n <= 262144 and n % STEP == 0 for n in args.lengths):
        parser.error("--lengths must be multiples of 2048 from 2048 through 262144")
    path = args.model.expanduser().resolve()
    if not all((path / file).is_file() for file in ("config.json", "tokenizer.json")):
        parser.error("--model must contain config.json and tokenizer.json")

    info = mx.device_info()
    limit = info["max_recommended_working_set_size"]
    mx.set_wired_limit(limit)
    mx.set_cache_limit(8 * 2**30)
    print(f"MLX {mx.__version__}, {info['device_name']}, {STEP} tokens per step", flush=True)
    tokens = inventory(path, max(args.lengths))
    mx.eval(tokens)
    model = load_model(path)
    cache = model.make_cache()
    for end in range(STEP, max(args.lengths) + 1, STEP):
        chunk = tokens[:, end - STEP : end]
        if end in args.lengths:
            # Allow for the cloned prefix and the stock selector's score buffers.
            if mx.get_active_memory() + 30 * 2**30 * end / 524288 > 0.93 * limit:
                raise MemoryError(f"Insufficient estimated working memory at {end} tokens")
            print(f"\nContext {end} tokens", flush=True)
            measure(model, chunk, cache)
        if end < max(args.lengths):
            # All three variants start with the same prefix built by the combined path.
            with variant("both"):
                model(chunk, cache=cache, skip_logits=True)
                mx.eval([c.state for c in cache])


if __name__ == "__main__":
    main()
