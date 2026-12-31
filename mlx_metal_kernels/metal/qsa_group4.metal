// SPDX-License-Identifier: Apache-2.0 AND MIT
// Portions adapted from mlx-vlm 0.8.3 mlx_vlm/models/qwen4_exp/qsa_kernel.py.
// Copyright © 2025 Prince Canuma
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
//
// Modified from vllm-project/vllm-metal at 31d4205a, qsa_sparse_attention.metal.
// Full 8-head tiles only. Load Q directly and store the normalized result
// directly from registers. Each SIMD group stages and consumes its own 64
// dimensions of K/V, with eight lanes per four-token group.
// LINEAR_KV uses [1, 2, length, 256]. Paged uses [pages, 16, 2, 256].
// Support independent K/V strides and scalar reads from unaligned views.
// SPLITS > 1 stripes the tiles of one row over several threadgroups and writes
// FP32 partials plus their maximum and sum. qsa_merge.metal combines them.
static_assert(TILE_KV == 16 && GROUP == 4 && BLOCK_SIZE == 16);
static_assert(D_SIZE == 256 && NUM_Q_HEADS == 16 && GQA_FACTOR == 8);
static_assert(TOPK_GROUPS % 4 == 0 && sizeof(T) == 2);
static_assert(PARTIAL ? SPLITS > 1 && SPLITS <= 32 : SPLITS == 1);
constexpr int D_SPLIT = 4, TK = 2, LD = D_SIZE / D_SPLIT + 8, TD_O = 8;
using vec2T = vec<T, 2>;
using vec2F = vec<float, 2>;

const int row = int(threadgroup_position_in_grid.y);
const int head = int(threadgroup_position_in_grid.z);
const int sg = int(simdgroup_index_in_threadgroup);
const int lane = int(thread_index_in_simdgroup);
const int d_base = sg * TD_O;
#if LINEAR_KV
const int64_t capacity = k_cache_shape[2];
#else
const int request = row_requests[row];
const bool active = request >= 0 && request < block_tables_shape[0];
const int64_t capacity = active ? int64_t(block_tables_shape[1]) * BLOCK_SIZE : 0;
#endif
const int end = query_ends[row];
const int query_end = end >= 0 && end <= capacity ? end : 0;
const int tail = query_end % GROUP;
const int64_t offset = (int64_t(row) * NUM_Q_HEADS + head * 8) * D_SIZE;
auto row_groups = selected_groups + int64_t(row) * TOPK_GROUPS;

// A short prefix normally has leading padding. Future IDs can displace it,
// so skip only tiles whose last ID is still negative in the sorted list.
int start = max(TOPK_GROUPS - query_end / GROUP, 0) / 4;
if (start > 0 && row_groups[start * 4 - 1] >= 0) start = 0;
const int stop = TOPK_GROUPS / 4 + int(tail != 0);
#if !LINEAR_KV
auto table = block_tables + int64_t(active ? request : 0) * block_tables_strides[0];
#endif

const int first = start + int(threadgroup_position_in_grid.x);
#if PARTIAL
const int64_t cell = (int64_t(row) * NUM_Q_HEADS + head * 8) * SPLITS
                   + threadgroup_position_in_grid.x;
if (first >= stop) {
  // The merge ignores the partials of a split whose sum is zero.
  const int h = int(thread_position_in_threadgroup.x);
  if (h < 8) {
    stats[(cell + h * SPLITS) * 2] = -INFINITY;
    stats[(cell + h * SPLITS) * 2 + 1] = 0.0f;
  }
  return;
}
#endif

// Each SIMD group stages only the 64 dimensions it consumes. No other
// SIMD group accesses this part of the keys, values or validity mask.
constexpr int slice_size = TILE_KV * LD;
alignas(uint4) threadgroup T K_buf[D_SPLIT * slice_size];
alignas(uint4) threadgroup T V_buf[D_SPLIT * slice_size];
threadgroup uchar valid_buf[D_SPLIT * TILE_KV];
auto K_smem = K_buf + sg * slice_size;
auto V_smem = V_buf + sg * slice_size;
auto valid_slot = valid_buf + sg * TILE_KV;
constexpr int score_size = D_SPLIT * TK * 32;
threadgroup vec2F scores[2 * score_size];

vec2T Qreg[TD_O];
#pragma unroll
for (int dd = 0; dd < TD_O; ++dd) {
  simdgroup_matrix<T, 8, 8> tmp;
  simdgroup_load(tmp, queries + offset + (d_base + dd) * 8, D_SIZE);
  Qreg[dd] = reinterpret_cast<thread vec2T&>(tmp.thread_elements());
}

const int fn = ((lane >> 3) & 1) * 4 + (lane & 1) * 2;
float max_score = -INFINITY;
float sum_score = 0.0f;
vec2F Oreg[TD_O];
#pragma unroll
for (int dd = 0; dd < TD_O; ++dd) Oreg[dd] = vec2F(0.0f);

// Prime the first tile, then overlap the next K/V reads with the current
// softmax and PV. The last iteration consumes the final tile without a read.
uint4 next_k[GROUP], next_v[GROUP];
int next_count = 0;
for (int tile = first; tile < stop + SPLITS; tile += SPLITS) {
  // Eight lanes read a four-token group, eight elements per lane.
  const int g = lane / 8;
  const int d = (lane % 8) * 8;
  if (tile > first) {
    #pragma unroll
    for (int j = 0; j < GROUP; ++j) {
      const int t = g * GROUP + j;
      *reinterpret_cast<threadgroup uint4*>(K_smem + t * LD + d) = next_k[j];
      *reinterpret_cast<threadgroup uint4*>(V_smem + t * LD + d) = next_v[j];
      if (lane % 8 == 0) valid_slot[t] = j < next_count;
    }
  }

  if (tile < stop) {
    const int slot = tile * 4 + g;
    const bool full = slot < TOPK_GROUPS;
    const int group = full ? int(row_groups[slot]) : query_end / GROUP;
    const bool valid = group >= 0 && (!full || group < query_end / GROUP);
    const int position = valid ? group * GROUP : 0;
    int n = valid ? (full ? GROUP : (g == 0 ? tail : 0)) : 0;
#if LINEAR_KV
    const int64_t ks = k_cache_strides[2], vs = v_cache_strides[2];
    const int64_t kb = int64_t(position) * ks + head * k_cache_strides[1];
    const int64_t vb = int64_t(position) * vs + head * v_cache_strides[1];
#else
    const int page = table[position / BLOCK_SIZE];
    if (page < 0 || page >= k_cache_shape[0]) n = 0;
    const int64_t ks = k_cache_strides[1], vs = v_cache_strides[1];
    const int64_t kb = int64_t(page) * k_cache_strides[0]
                     + (position % BLOCK_SIZE) * ks + head * k_cache_strides[2];
    const int64_t vb = int64_t(page) * v_cache_strides[0]
                     + (position % BLOCK_SIZE) * vs + head * v_cache_strides[2];
#endif
    #pragma unroll
    for (int j = 0; j < GROUP; ++j) {
      uint4 keys = uint4(0), values = uint4(0);
      if (j < n) {
        auto kp = k_cache + kb + j * ks + (d_base * 8 + d) * k_cache_strides[3];
        auto vp = v_cache + vb + j * vs + (d_base * 8 + d) * v_cache_strides[3];
        if (k_cache_strides[3] == 1 && v_cache_strides[3] == 1 &&
            __builtin_is_aligned(kp, 16) && __builtin_is_aligned(vp, 16)) {
          keys = *reinterpret_cast<device const uint4*>(kp);
          values = *reinterpret_cast<device const uint4*>(vp);
        } else {
          #pragma unroll
          for (int i = 0; i < 8; ++i) {
            reinterpret_cast<thread T*>(&keys)[i] = kp[i * k_cache_strides[3]];
            reinterpret_cast<thread T*>(&values)[i] = vp[i * v_cache_strides[3]];
          }
        }
      }
      next_k[j] = keys;
      next_v[j] = values;
    }
    next_count = n;
  }
  if (tile == first) continue;

  simdgroup_barrier(mem_flags::mem_threadgroup);
  vec2F Sreg[TK];
  // QK^T partial MMA over this SIMD group's D slice, then sum across D_SPLIT.
  #pragma unroll
  for (int k = 0; k < TK; ++k) Sreg[k] = vec2F(0.0f);
  #pragma unroll
  for (int dd = 0; dd < TD_O; ++dd) {
    simdgroup_matrix<T, 8, 8> q_frag;
    reinterpret_cast<thread vec2T&>(q_frag.thread_elements()) = Qreg[dd];
    #pragma unroll
    for (int k = 0; k < TK; ++k) {
      simdgroup_matrix<T, 8, 8> k_frag;
      simdgroup_load(k_frag, K_smem + k * 8 * LD + dd * 8, LD, ulong2(0), true);
      simdgroup_matrix<float, 8, 8> s_frag;
      reinterpret_cast<thread vec2F&>(s_frag.thread_elements()) = Sreg[k];
      simdgroup_multiply_accumulate(s_frag, q_frag, k_frag, s_frag);
      Sreg[k] = reinterpret_cast<thread vec2F&>(s_frag.thread_elements());
    }
  }

  // A single full barrier publishes scores across dimension slices. Alternate
  // buffers so the next full barrier also closes every read before reuse.
  // The iteration index must alternate even when SPLITS is even.
  auto S_xchg = scores + (((tile - first) / SPLITS) & 1) * score_size;
  #pragma unroll
  for (int k = 0; k < TK; ++k) S_xchg[(int(sg) * TK + k) * 32 + int(lane)] = Sreg[k];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  #pragma unroll
  for (int k = 0; k < TK; ++k) {
    vec2F acc = S_xchg[k * 32 + int(lane)];
    #pragma unroll
    for (int p = 1; p < D_SPLIT; ++p) acc += S_xchg[(p * TK + k) * 32 + int(lane)];
    Sreg[k] = acc;
  }

  // Convert differences to base two only after subtracting the maximum.
  // Each row spans four lanes differing in bits {0, 3}.
  float row_max = -INFINITY;
  #pragma unroll
  for (int k = 0; k < TK; ++k) {
    #pragma unroll
    for (int jj = 0; jj < 2; ++jj) {
      float s = valid_slot[k * 8 + fn + jj] ? (Sreg[k][jj] * scale[0]) : -INFINITY;
      Sreg[k][jj] = s;
      row_max = max(row_max, s);
    }
  }
  row_max = max(row_max, simd_shuffle_xor(row_max, ushort(1)));
  row_max = max(row_max, simd_shuffle_xor(row_max, ushort(8)));
  float new_max = max(max_score, row_max);
  float factor = (new_max > max_score)
                     ? ((max_score == -INFINITY) ? 0.0f : fast::exp2((max_score - new_max) * M_LOG2E_F))
                     : 1.0f;
  max_score = new_max;

  float row_sum = 0.0f;
  #pragma unroll
  for (int k = 0; k < TK; ++k) {
    #pragma unroll
    for (int jj = 0; jj < 2; ++jj) {
      float p = (Sreg[k][jj] == -INFINITY) ? 0.0f : fast::exp2((Sreg[k][jj] - new_max) * M_LOG2E_F);
      Sreg[k][jj] = p;
      row_sum += p;
    }
  }
  row_sum += simd_shuffle_xor(row_sum, ushort(1));
  row_sum += simd_shuffle_xor(row_sum, ushort(8));
  sum_score = sum_score * factor + row_sum;
  #pragma unroll
  for (int dd = 0; dd < TD_O; ++dd) Oreg[dd] *= factor;

  // PV accumulation (FP32 P x T V -> FP32 O).
  #pragma unroll
  for (int k = 0; k < TK; ++k) {
    simdgroup_matrix<float, 8, 8> p_frag;
    reinterpret_cast<thread vec2F&>(p_frag.thread_elements()) = Sreg[k];
    #pragma unroll
    for (int dd = 0; dd < TD_O; ++dd) {
      simdgroup_matrix<T, 8, 8> v_frag;
      simdgroup_load(v_frag, V_smem + k * 8 * LD + dd * 8, LD);
      simdgroup_matrix<float, 8, 8> o_frag;
      reinterpret_cast<thread vec2F&>(o_frag.thread_elements()) = Oreg[dd];
      simdgroup_multiply_accumulate(o_frag, p_frag, v_frag, o_frag);
      Oreg[dd] = reinterpret_cast<thread vec2F&>(o_frag.thread_elements());
    }
  }
  // Finish all reads of this slice before staging the next tile.
  simdgroup_barrier(mem_flags::mem_threadgroup);
}

#if PARTIAL
if (sg == 0 && fn == 0) {
  const int h = (lane >> 4) * 4 + ((lane >> 1) & 3);
  stats[(cell + h * SPLITS) * 2] = max_score;
  stats[(cell + h * SPLITS) * 2 + 1] = sum_score;
}
#pragma unroll
for (int j = 0; j < TD_O; ++j) {
  simdgroup_matrix<float, 8, 8> value;
  reinterpret_cast<thread vec2F&>(value.thread_elements()) = Oreg[j];
  simdgroup_store(value, partials + cell * D_SIZE + (d_base + j) * 8, SPLITS * D_SIZE);
}
#else
const float inv_sum = sum_score > 0.0f ? 1.0f / sum_score : 0.0f;
#pragma unroll
for (int j = 0; j < TD_O; ++j) {
  simdgroup_matrix<T, 8, 8> value;
  reinterpret_cast<thread vec2T&>(value.thread_elements()) = vec2T(Oreg[j] * inv_sum);
  simdgroup_store(value, out + offset + (d_base + j) * 8, D_SIZE);
}
#endif
