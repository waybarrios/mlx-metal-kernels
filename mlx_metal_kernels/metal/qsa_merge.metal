// SPDX-License-Identifier: Apache-2.0
// Modified from vllm-project/vllm-metal at 31d4205a, qsa_sparse_attention_reduce.metal.
// One SIMD group merges one 32-column stripe of a query head. Empty splits
// have a zero sum and their partials are never read.
const int64_t head = threadgroup_position_in_grid.y;
const int lane = int(thread_index_in_simdgroup);
const int column = int(threadgroup_position_in_grid.z) * 32 + lane;
const int64_t base = head * SPLITS;
float peak = -INFINITY, sum = 0.0f;
if (lane < SPLITS) {
  peak = stats[2 * (base + lane)];
  sum = stats[2 * (base + lane) + 1];
}
const float largest = simd_max(peak);
if (largest == -INFINITY) {
  out[head * D_SIZE + column] = T(0);
  return;
}
const float gain = sum > 0.0f ? fast::exp2((peak - largest) * M_LOG2E_F) : 0.0f;
const float total = simd_sum(sum * gain);
float acc = 0.0f;
#pragma unroll
for (int s = 0; s < SPLITS; ++s) {
  const float weight = simd_shuffle(gain, ushort(s));
  if (weight != 0.0f) acc += weight * partials[(base + s) * D_SIZE + column];
}
out[head * D_SIZE + column] = T(total > 0.0f ? acc / total : 0.0f);
