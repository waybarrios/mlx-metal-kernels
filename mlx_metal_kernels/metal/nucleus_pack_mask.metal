// SPDX-License-Identifier: Apache-2.0
uint t = thread_position_in_grid.x;
uint lane = thread_index_in_simdgroup;
uint mask = simd_sum(cdf[t] > threshold ? (1u << (t % 32)) : 0u);
if (lane == 0) {
    bits[t / 32] = mask;
    sizes[t / 32] = popcount(mask);
}
