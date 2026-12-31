// SPDX-License-Identifier: Apache-2.0
uint t = thread_position_in_grid.x;
uint base = t - t % V;
uint dst = base + idx[t];
uint last = base + V - 1;
#if PACKED_MASK
// Subtract the surviving lanes to the right for an inclusive prefix.
// 0xfffffffe shifted by lane 31 is zero without a shift by 32.
#define COUNT(i) (counts[(i) / 32] - popcount(bits[(i) / 32] & (0xfffffffeu << ((i) % 32))))
bool ok = (bits[t / 32] & (1u << (t % 32))) != 0;
#else
#define COUNT(i) counts[i]
bool ok = counts[t] > (t == base ? 0u : counts[t-1]);
#endif
uint cur = COUNT(t);
if (ok && COUNT(last) > K) {
    T x = logp[dst];
    uint cutoff = COUNT(last) - K;
    ok = cur > cutoff;
    // Ties must be traversed in token order, even at the threshold.
    if ((!ok && t < last && logp[base+idx[t+1]] == x) ||
        (ok && t > base && logp[base+idx[t-1]] == x)) {
        uint lo = base, hi = t;
        while (lo < hi) {
            uint mid = (lo + hi) / 2;
            if (logp[base+idx[mid]] < x) lo = mid+1;
            else hi = mid;
        }
        uint before = lo == base ? 0 : COUNT(lo-1);
        lo = t;
        hi = last;
        while (lo < hi) {
            uint mid = (lo + hi + 1) / 2;
            if (logp[base+idx[mid]] > x) hi = mid-1;
            else lo = mid;
        }
        ok = COUNT(last) - COUNT(lo) + cur - before <= K;
    }
}
out[dst] = ok ? logp[dst] : T(-INFINITY);
#undef COUNT
