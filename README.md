# MLX Metal Kernels

Metal kernels for faster inference with MLX [1] on Apple silicon. MLX is the only runtime dependency.

We want these kernels to work with any model. The sampling filter and chunk averages already do. Group selection and sparse attention only support Qwen4 for now, and [the plans](#status-and-plans) include other models.

On an M5 Max, replacing two operations in MLX-VLM [3] sped up Qwen4-35B-A3B's final prefill step by **1.31× at 8K tokens and 1.77× at 256K**. At 256K, processing the last 2,048 tokens took 1.26 seconds, down from 2.24 seconds.

Qwen Sparse Attention (QSA) [2] scores groups of four tokens. For each query, `select_groups` picks up to 512 complete groups with the highest scores. `sparse_attention` reads those groups and any tokens in the last incomplete group.

![Whole-model prefill speedup over MLX-VLM from 8K to 256K tokens. Group selection alone reaches 1.33× and both kernels reach 1.77×.](docs/figures/model.png)

*Figure 1. Whole-model prefill speedup for one request with 8-bit weights [4]. The dotted line marks MLX-VLM at each context length. Higher is better. At 8K the gain from selection alone was within run-to-run variation.*

## Install

```sh
python -m pip install .
```

You need Python 3.10 or newer and MLX 0.32.5 or newer on Apple silicon.

```python
import mlx.core as mx
from mlx_metal_kernels import chunk_means, top_p_top_k

scores = mx.arange(96, dtype=mx.float32)
print(chunk_means(scores).tolist())  # [15.5, 47.5, 79.5]

logits = mx.array([[1.0, -0.2, 2.1, 0.5]])
logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
filtered = top_p_top_k(logp, top_p=0.9, top_k=2)
```

| Function | What it does | Works with | Input limits |
|---|---|---|---|
| `top_p_top_k` | Applies nucleus [5] and top-k [6] filtering to normalized log probabilities | Any language model | Both filters active |
| `chunk_means` | Averages scores in chunks | Any model | 1D floating-point arrays. FP32 chunks of 32 use the Metal kernel. Other supported inputs use standard MLX |
| `select_groups` | Picks up to 512 groups with the highest scores per query row | Qwen4 | One request, 4 indexer heads of size 128, up to 65,536 groups (262,144 tokens), finite scores |
| `sparse_attention` | Attends to the selected groups, over a contiguous or a paged cache | Qwen4 | 16 query heads, 2 KV heads, head size 256, FP16 or BF16 |

The package supports inference only. Installing it leaves model classes unchanged. The function docstrings list tensor layouts and required metadata. For other shapes, use the model's usual attention path. If you update MLX, rerun the tests to check that it still resolves ties the same way.

## Status and plans

The sampling filter handles different vocabulary sizes. The sparse kernels use the head counts, head sizes and four-token groups of Qwen4-35B-A3B.

Next we plan to work on:

1. A general top-k kernel. In a preliminary test on 2,048 rows, selecting the best 2,048 of 32,768 scores per row took 15.5 ms with MLX `argpartition` and 10.9 ms with PyTorch MPS `topk`. They selected the same set of indices on 99.7% of rows. Finding only the maximum per row with MLX took 0.7 ms.
2. Sparse attention for other head counts, head sizes and group sizes.
3. Tests on other Apple chips. So far we have only used one M5 Max.

Contributions are welcome. If you want to add a kernel, support another model or run the benchmarks on a different Mac, open an issue or a pull request.

## How the kernels work

### Group selection

MLX-VLM scores every group and calls `mx.argpartition` to keep the best 512. On Metal, [MLX 0.32.5 sorts the entire row](https://github.com/ml-explore/mlx/blob/v0.32.5/mlx/backend/metal/sort.cpp#L319-L329). In a 2,048-row test at 128K context, that sort alone took longer than sparse attention.

`select_groups` computes the same scores. For long rows it finds the cutoff in four steps.

1. Sample 1,536 evenly spaced scores to estimate a cutoff that about 950 groups should pass.
2. Scan the row once and keep positive scores at or above that estimate.
3. Use a radix search on the FP32 bits to find the 512th highest score among the candidates.
4. Mark the selected groups in a bitmap and write their IDs in ascending order.

If the sample leaves too few or too many candidates, the kernel can search the full row. When fewer than 512 scores are positive, it fills the remaining slots from groups that scored zero. Higher group IDs win ties, as in `mx.argpartition` on MLX 0.32.5. In a separate check of 122,900 query rows captured from Qwen4, every selected ID matched MLX-VLM.

![Group selection at six context lengths. This package took the least time, followed by the ggml Metal backend used by llama.cpp.](docs/figures/selection.png)

*Figure 2. Time to select groups for 2,048 query rows, relative to this package at the same context length. Shorter bars are better. For example, at 256K, MLX-VLM took 5.38 times as long to select the same groups.*

The gain depends on how many rows the kernel processes together. On synthetic inputs with 32K to 256K tokens, selection ran 1.0× to 1.3× as fast as MLX-VLM for one row and 2.7× to 4.8× as fast for 512 rows.

### Sparse attention

`sparse_attention` builds on the QSA shader in vllm-metal [7]. That shader reads a paged KV cache [8] and shares each KV head among eight query heads [9]. We changed how the shader moves data and coordinates work across threads.

- Each SIMD group loads only the 64 dimensions it uses. The threadgroup needs one full barrier per 16-token tile.
- The shader prefetches the next K/V tile while it computes the current one.
- Queries and results move directly between device memory and registers.
- The same source supports contiguous and paged caches, separate K and V strides, and unaligned views.

With the default `splits=1`, both cache layouts matched vllm-metal bit for bit in all the attention comparisons below.

For decode with up to about 16 rows and 512 groups per row, try `splits=32`. It distributes each row across 32 threadgroups and merges their partial results in FP32. This costs about 0.5 MiB per row and can change rounding. On two single-row Qwen4 traces, median times with a paged cache were within 1% of vllm-metal using the same split count.

![Attention time for seven implementations from 8K to 256K tokens. The closest baseline, vllm-metal, took 1.13 to 1.17 times as long as this package.](docs/figures/attention.png)

*Figure 3. Attention time for 2,048 query rows, relative to this package's paged kernel. All implementations read the same groups. Shorter bars are better. At 256K the time saved over vllm-metal varied by layer, from 4% to 18%.*

### Sampling

`top_p_top_k` stores one bit per token in the nucleus mask and counts set bits to find the cutoff. With vocabularies of 128,256 and 151,936 tokens, it took 21% to 26% less time per call than MLX-LM 0.31.3 across twelve comparisons. The filtered values matched MLX-LM in all 360 test cases.

## Results

The first two tables show milliseconds per layer for 2,048 query rows, with the ratio to this package in parentheses. Lower is better. The [whole-model table](#whole-model) reports the time for the full prefill step.

We captured two sparse layers of Qwen4 on one prompt. For each layer and context length we took the median of 16 attention calls or 10 selection calls. The tables and charts use the geometric mean of the two layer medians.

### Sparse attention

| Implementation | 8K | 16K | 32K | 64K | 128K | 256K |
|---|---:|---:|---:|---:|---:|---:|
| This package | **8.9** | **11.3** | **11.4** | **11.4** | **12.9** | **13.4** |
| vllm-metal [7] | 10.4 (1.17×) | 12.9 (1.14×) | 13.2 (1.15×) | 13.2 (1.16×) | 15.0 (1.16×) | 15.1 (1.13×) |
| llama.cpp, ggml Metal [10] | 27.8 (3.12×) | 34.4 (3.04×) | 34.8 (3.04×) | 34.3 (3.01×) | 41.1 (3.18×) | 40.8 (3.04×) |
| MLX-VLM [3] | 35.3 (3.96×) | 45.1 (3.99×) | 47.2 (4.12×) | 50.7 (4.44×) | 55.7 (4.31×) | 58.3 (4.34×) |
| PyTorch MPS [12] | 65.8 (7.38×) | 76.3 (6.74×) | 78.8 (6.88×) | 79.4 (6.96×) | 86.7 (6.71×) | 90.8 (6.78×) |
| MLX attention [1] | 146.0 (16.39×) | 166.7 (14.73×) | 176.3 (15.41×) | 184.0 (16.12×) | 201.8 (15.63×) | 216.7 (16.16×) |
| vllm-mlx [11] | 145.6 (16.35×) | 168.3 (14.87×) | 177.7 (15.53×) | 181.9 (15.94×) | 204.2 (15.81×) | 213.6 (15.93×) |

We used the groups Qwen4 selected with the same synthetic queries, keys and values for every implementation. All outputs were within 0.0004 of an FP32 reference. This package matched vllm-metal bit for bit. The timings exclude group selection.

MLX attention, vllm-mlx and PyTorch used dense attention. Their times include gathering the selected keys and values. We tested several batch sizes and used the fastest settings we found, processing 128 rows at a time for MLX and vllm-mlx and 512 for PyTorch. For ggml we prepared the token IDs and FP32 queries before timing. The other implementations used FP16 queries.

### Group selection

| Implementation | 8K | 16K | 32K | 64K | 128K | 256K |
|---|---:|---:|---:|---:|---:|---:|
| This package | **0.66** | **0.95** | **1.53** | **2.73** | **5.86** | **10.71** |
| vllm-metal [7] | 1.42 (2.14×) | 3.06 (3.24×) | 6.59 (4.32×) | 13.87 (5.09×) | 29.63 (5.05×) | 65.09 (6.08×) |
| llama.cpp, ggml Metal [10] | 1.14 (1.72×) | 2.02 (2.14×) | 3.72 (2.44×) | 7.20 (2.64×) | 14.18 (2.42×) | 28.06 (2.62×) |
| MLX-VLM [3] | 1.36 (2.04×) | 2.81 (2.97×) | 5.91 (3.87×) | 12.49 (4.58×) | 26.82 (4.58×) | 57.59 (5.38×) |
| PyTorch MPS [12] | 1.68 (2.53×) | 2.95 (3.12×) | 5.96 (3.91×) | 12.37 (4.54×) | 26.40 (4.50×) | 56.73 (5.30×) |

The selection test starts with queries and pooled keys captured from Qwen4. The MLX and PyTorch paths score in FP32 and return sorted group IDs. The ggml graph starts with FP32 inputs and a prepared mask, then returns unordered IDs. We compared the sets of IDs. On this model, vllm-mlx uses MLX-VLM's selector. Plain MLX provides the operations that implement it.

This package and vllm-metal matched MLX-VLM on all 24,576 rows. The ggml backend chose one different group in 6 rows and PyTorch did so in 5. All but one of those rows had tied scores in MLX-VLM. In the remaining row, both backends saw a tie where MLX-VLM's scores differed by less than 0.000001.

At 256K, peak temporary memory was 2.0 GiB for this package, 5.2 GiB for MLX-VLM and 0.2 GiB for vllm-metal. The vllm-metal selector split the work into 30 smaller batches to save memory. All MLX paths used a 24 GiB buffer cache for this comparison.

We timed vllm-metal `31d4205a`, ggml 1.2.0, MLX-VLM 0.8.1, PyTorch 2.15.0, MLX 0.32.5 and vllm-mlx 0.7.0. The [figure data](docs/figures/results.json) include the individual layer medians.

### Whole model

| Context | MLX-VLM | With `select_groups` | With both kernels | Time saved | Speedup |
|---|---:|---:|---:|---:|---:|
| 8K | 955 ms | 948 ms | 730 ms | 24% | 1.31× |
| 16K | 1,057 ms | 1,037 ms | 778 ms | 26% | 1.36× |
| 32K | 1,106 ms | 1,069 ms | 792 ms | 28% | 1.40× |
| 64K | 1,216 ms | 1,111 ms | 816 ms | 33% | 1.49× |
| 128K | 1,609 ms | 1,388 ms | 1,023 ms | 36% | 1.57× |
| 256K | 2,237 ms | 1,683 ms | 1,261 ms | 44% | 1.77× |

Each time is the geometric mean of six runs, one for each ordering of the three variants. We built the prefix cache with both kernels and gave each variant a copy of that cache. We timed the last 2,048-token prefill step ending at each context length, excluding cache copies and the final logits.

In separate checks at all six lengths, selection alone reproduced MLX-VLM's last-token logits exactly. Using both kernels changed some logits but kept the same highest-scoring token. These checks do not measure generation quality.

### Limits of these measurements

- We used one M5 Max with 128 GB of memory, macOS 27 and MLX 0.32.5. The shaders assume 32 threads per SIMD group.
- GPU clock speeds varied during testing. Compare methods at the same context length, where we interleaved the runs. Differences between context lengths also reflect changes in clock speed.
- The whole-model comparison covers one inventory prompt, one request at a time and one MLX-VLM baseline. It measures prefill only. The regular single-token path in MLX-VLM 0.8.1 uses dense attention by default.
- We timed llama.cpp through its ggml Metal operations and vllm-metal through its attention kernel and group selector. We did not run a whole model in either one.
- In 26 of the 84 attention comparisons, the slowest call took more than 1.25 times the median, with a maximum of 1.57 times the median. We kept these measurements. None of the 60 selection comparisons crossed that threshold.

## Reproduce

Run these commands from the repository root.

```sh
python -m pip install '.[test]'
python -m pytest -q tests

python -m benchmarks.bench_select
python -m benchmarks.bench_qsa --lengths 131072 260096
python -m benchmarks.bench_chunk_means
```

For the remaining benchmarks, install the pinned MLX-LM and MLX-VLM versions with `python -m pip install '.[bench]'`. Replace the model paths with local checkpoint directories.

```sh
python -m benchmarks.bench_qsa_prefill --packed --lengths 131072 260096
python -m benchmarks.bench_qwen_prefill --model /path/to/Qwen4-35B-A3B-8bit --lengths 8192 16384 32768 65536 131072 262144
python -m benchmarks.bench_mlx_sampling /path/to/local/model
```

The 8-bit Qwen4 weights [4] alone take about 57 GiB. `bench_qwen_prefill` needs additional memory for the cache and temporary arrays. It replaces the two operations only in the benchmark process.

`bench_select` uses synthetic inputs, so its timings can differ from Figure 2. The repository does not include the full cross-framework benchmark harnesses.

## References

1. A. Hannun, J. Digani, A. Katharopoulos, R. Collobert. *MLX: Efficient and flexible machine learning on Apple silicon.* 2023. [ml-explore/mlx](https://github.com/ml-explore/mlx)
2. Z. Qiu et al. *On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability.* 2026. [arXiv:2608.30320](https://arxiv.org/abs/2608.30320). Describes Qwen Sparse Attention (QSA).
3. P. Canuma and contributors. *MLX-VLM*, version 0.8.1. [Neywa-Labs/mlx-vlm](https://github.com/Neywa-Labs/mlx-vlm)
4. Qwen Team. *Qwen4-35B-A3B.* 2026. [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B). Timed with the 8-bit MLX conversion of a fine-tuned variant, [mlx-community/Qwen4-35B-A3B-Uncensored-v2-MLX-8bit](https://huggingface.co/mlx-community/Qwen4-35B-A3B-Uncensored-v2-MLX-8bit).
5. A. Holtzman, J. Buys, L. Du, M. Forbes, Y. Choi. *The Curious Case of Neural Text Degeneration.* ICLR 2020. [arXiv:1904.09751](https://arxiv.org/abs/1904.09751)
6. A. Fan, M. Lewis, Y. Dauphin. *Hierarchical Neural Story Generation.* ACL 2018. [arXiv:1805.04833](https://arxiv.org/abs/1805.04833)
7. vLLM project. *vllm-metal*, commit 31d4205a. [vllm-project/vllm-metal](https://github.com/vllm-project/vllm-metal/tree/31d4205a09b9822a03a106f81095bc002d5d2159)
8. W. Kwon, Z. Li, S. Zhuang, Y. Sheng, L. Zheng, C. H. Yu, J. E. Gonzalez, H. Zhang, I. Stoica. *Efficient Memory Management for Large Language Model Serving with PagedAttention.* SOSP 2023. [arXiv:2309.06180](https://arxiv.org/abs/2309.06180)
9. J. Ainslie, J. Lee-Thorp, M. de Jong, Y. Zemlyanskiy, F. Lebrón, S. Sanghai. *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints.* EMNLP 2023. [arXiv:2305.13245](https://arxiv.org/abs/2305.13245)
10. G. Gerganov and contributors. *llama.cpp* and *ggml*. We used ggml version 1.2.0. [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp), [ggml-org/ggml](https://github.com/ggml-org/ggml/tree/v1.2.0)
11. W. Barrios. *Native LLM and MLLM Inference at Scale on Apple Silicon.* 2026. [arXiv:2601.19139](https://arxiv.org/abs/2601.19139), [waybarrios/vllm-mlx](https://github.com/waybarrios/vllm-mlx)
12. J. Ansel et al. *PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation.* ASPLOS 2024. [doi:10.1145/3620665.3640366](https://doi.org/10.1145/3620665.3640366). We used the MPS backend of version 2.15.0.

## License

Apache-2.0 and MIT. [NOTICE](NOTICE) lists the code adapted from vllm-metal and MLX-VLM.
