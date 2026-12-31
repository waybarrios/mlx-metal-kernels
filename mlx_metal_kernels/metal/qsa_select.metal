// SPDX-License-Identifier: Apache-2.0
// Exact top-512 group selection for one row per threadgroup of 256 threads.
//
// 1. Estimate a cut-off score from evenly spaced samples.
// 2. Read the row once and collect the groups at or above it.
// 3. Find the exact 512th score among those candidates, digit by digit.
// 4. Mark the kept groups in bitmaps.
// 5. Write the IDs in ascending order.
// If the estimate leaves too few or too many candidates, steps 3 and 4 use the whole row, so the result never depends on it.
//
// The path output is for tests: 0 candidates, 1 fewer than 512 positive scores, 2 whole row, 3 nothing to choose.
constexpr int T = 256, K = 512, CAP = 1536, TARGET = 952;
constexpr int WORDS = (G + 31) / 32;
static_assert(G > 0 && G <= 65536);

const int row = int(threadgroup_position_in_grid.y);
const int tid = int(thread_position_in_threadgroup.x);
const int lane = int(thread_index_in_simdgroup);
const int visible = clamp(int(counts[row]), 0, G);
device const float* p = products + int64_t(row) * G;
const int64_t next_head = int64_t(products_shape[2]) * G;
device int* put = ids + int64_t(row) * K;

if (visible <= K) {
  for (int j = tid; j < K; j += T)
    put[j] = max(j - (K - visible), -1);
  if (tid == 0)
    path[row] = 3;
  return;
}

threadgroup uint value[CAP];
threadgroup uint group[CAP];
threadgroup atomic_uint hist[256];
threadgroup atomic_uint above[WORDS], level[WORDS];
threadgroup atomic_uint found;
threadgroup uint pick[2];

// Scores are never negative, so their bits sort like their values.
auto score = [&](int i) -> uint {
  float s = max(p[i], 0.0f);
#pragma unroll
  for (int h = 1; h < 4; ++h)
    s += max(p[h * next_head + i], 0.0f);
  s = s / 11.313708498984761f;  // sqrt(128). Multiplying by the inverse rounds differently.
  return s > 0.0f ? as_type<uint>(s) : 0u;
};

// Bits of the rank-th largest value among n, and how many are larger.
auto search = [&](int n, int rank, auto load, thread uint& bits, thread int& larger) {
  bits = 0;
  larger = 0;
  for (int shift = 24; shift >= 0; shift -= 8) {
    atomic_store_explicit(&hist[tid], 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int j = tid; j < n; j += T) {
      const uint b = load(j);
      if (shift == 24 || (b >> (shift + 8)) == (bits >> (shift + 8)))
        atomic_fetch_add_explicit(&hist[(b >> shift) & 255], 1, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32) {
      int seen = larger, bin = 0, before = 0;
      bool done = false;
      for (int part = 0; part < 8 && !done; ++part) {
        const int mine = 255 - part * 32 - lane;
        const int c = int(atomic_load_explicit(&hist[mine], memory_order_relaxed));
        const int upto = seen + simd_prefix_inclusive_sum(c);
        const bool hit = upto >= rank && upto - c < rank;
        done = simd_any(hit);
        if (done) {
          bin = simd_max(hit ? mine : -1);
          before = simd_max(hit ? upto - c : -1);
        } else {
          seen += simd_sum(c);
        }
      }
      if (lane == 0) {
        pick[0] = uint(bin);
        pick[1] = uint(before);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bits |= pick[0] << shift;
    larger = int(pick[1]);
  }
};

for (int w = tid; w < WORDS; w += T) {
  atomic_store_explicit(&above[w], 0, memory_order_relaxed);
  atomic_store_explicit(&level[w], 0, memory_order_relaxed);
}
if (tid == 0)
  atomic_store_explicit(&found, 0, memory_order_relaxed);

// 1. A cut-off of zero makes every positive score a candidate.
uint cut = 0;
int unused = 0;
if (visible > CAP) {
  for (int j = tid; j < CAP; j += T)
    value[j] = score(int(int64_t(j) * visible / CAP));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  search(CAP, max(1, int(int64_t(TARGET) * CAP / visible)), [&](int j) { return value[j]; }, cut, unused);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// 2.
for (int i = tid; i - lane < visible; i += T) {
  const uint b = i < visible ? score(i) : 0u;
  const bool keep = i < visible && b >= max(cut, 1u);
  const uint before = simd_prefix_exclusive_sum(uint(keep)), n = simd_sum(uint(keep));
  if (n) {
    uint base = 0;
    if (simd_is_first())
      base = atomic_fetch_add_explicit(&found, n, memory_order_relaxed);
    base = simd_broadcast_first(base) + before;
    if (keep && base < uint(CAP)) {
      value[base] = b;
      group[base] = uint(i);
    }
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const int n = int(atomic_load_explicit(&found, memory_order_relaxed));

// 3.
uint last = 0;
int larger = n;
bool zeros = false, full = false;
if (n <= CAP && n >= K) {
  search(n, K, [&](int j) { return value[j]; }, last, larger);
} else if (cut == 0 && n < K) {
  zeros = true;  // Every positive score stays, zero scores fill the rest.
} else {
  full = true;
  search(visible, K, score, last, larger);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// 4.
auto mark = [&](uint b, uint i) {
  if (b > last)
    atomic_fetch_or_explicit(&above[i / 32], 1u << (i % 32), memory_order_relaxed);
  else if (b == last)
    atomic_fetch_or_explicit(&level[i / 32], 1u << (i % 32), memory_order_relaxed);
};
if (full) {
  for (int i = tid; i < visible; i += T)
    mark(score(i), uint(i));
} else {
  for (int j = tid; j < n; j += T)
    mark(value[j], group[j]);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// 5. From the highest ID down, so that equal scores at the cut keep the higher IDs.
if (tid < 32) {
  int open = K - larger, slot = K - 1;
  for (int part = (WORDS + 31) / 32 - 1; part >= 0; --part) {
    const int w = part * 32 + 31 - lane;
    uint a = 0, e = 0;
    if (w < WORDS) {
      a = atomic_load_explicit(&above[w], memory_order_relaxed);
      e = atomic_load_explicit(&level[w], memory_order_relaxed);
      if (zeros) {
        const int left = visible - w * 32;
        e = left <= 0 ? 0u : ~a & (left >= 32 ? ~0u : (1u << left) - 1u);
      }
    }
    const int ties = popcount(e), quota = clamp(open - simd_prefix_exclusive_sum(ties), 0, ties);
    for (int drop = ties - quota; drop > 0; --drop)
      e &= e - 1;
    open = max(open - simd_sum(ties), 0);
    a |= e;
    const int c = popcount(a);
    int at = slot - simd_prefix_exclusive_sum(c);
    slot -= simd_sum(c);
    while (a) {
      const uint bit = 31 - clz(a);
      put[at--] = w * 32 + int(bit);
      a ^= 1u << bit;
    }
  }
}
if (tid == 0)
  path[row] = full ? 2 : zeros ? 1 : 0;
