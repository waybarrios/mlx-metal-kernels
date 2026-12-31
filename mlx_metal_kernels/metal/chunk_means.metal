// SPDX-License-Identifier: Apache-2.0
uint tid = thread_position_in_grid.x;
uint block = tid >> 5;
uint lane = tid & 31;
float val = 0.0f;
if (lane < 8) {
    uint i = block * 32 + lane * 4;
    for (uint j = 0; j < 4; j++) val += x[i + j];
}
float total = metal::simd_sum(val);
if (!lane) score[block] = total * (1.0f / 32.0f);
