from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
import struct
import time
from typing import Callable, Optional

import numpy as np
import pyopencl as cl

HASH_BYTES = 4
REDUNDANCY_PREFIX_BYTES = 12

AuditCallback = Optional[Callable[[str], None]]

OPENCL_KERNEL_SRC = r"""
#define F1(x, y, z) ((x) ^ (y) ^ (z))
#define F2(x, y, z) (((x) & (y)) | (~(x) & (z)))
#define F3(x, y, z) (((x) | ~(y)) ^ (z))
#define F4(x, y, z) (((x) & (z)) | ((y) & ~(z)))
#define F5(x, y, z) ((x) ^ ((y) | ~(z)))

#define FF(a, b, c, d, e, x, s) do { \
    (a) += F1((b), (c), (d)) + (x); \
    (a) = rotate((a), (uint)(s)) + (e); \
    (c) = rotate((c), 10u); \
} while (0)

#define GG(a, b, c, d, e, x, s) do { \
    (a) += F2((b), (c), (d)) + (x) + 0x5A827999u; \
    (a) = rotate((a), (uint)(s)) + (e); \
    (c) = rotate((c), 10u); \
} while (0)

#define HH(a, b, c, d, e, x, s) do { \
    (a) += F3((b), (c), (d)) + (x) + 0x6ED9EBA1u; \
    (a) = rotate((a), (uint)(s)) + (e); \
    (c) = rotate((c), 10u); \
} while (0)

#define II(a, b, c, d, e, x, s) do { \
    (a) += F4((b), (c), (d)) + (x) + 0x8F1BBCDCu; \
    (a) = rotate((a), (uint)(s)) + (e); \
    (c) = rotate((c), 10u); \
} while (0)

#define JJ(a, b, c, d, e, x, s) do { \
    (a) += F5((b), (c), (d)) + (x) + 0xA953FD4Eu; \
    (a) = rotate((a), (uint)(s)) + (e); \
    (c) = rotate((c), 10u); \
} while (0)

#define FFF(a, b, c, d, e, x, s) do { \
    (a) += F1((b), (c), (d)) + (x); \
    (a) = rotate((a), (uint)(s)) + (e); \
    (c) = rotate((c), 10u); \
} while (0)

#define GGG(a, b, c, d, e, x, s) do { \
    (a) += F2((b), (c), (d)) + (x) + 0x7A6D76E9u; \
    (a) = rotate((a), (uint)(s)) + (e); \
    (c) = rotate((c), 10u); \
} while (0)

#define HHH(a, b, c, d, e, x, s) do { \
    (a) += F3((b), (c), (d)) + (x) + 0x6D703EF3u; \
    (a) = rotate((a), (uint)(s)) + (e); \
    (c) = rotate((c), 10u); \
} while (0)

#define III(a, b, c, d, e, x, s) do { \
    (a) += F4((b), (c), (d)) + (x) + 0x5C4DD124u; \
    (a) = rotate((a), (uint)(s)) + (e); \
    (c) = rotate((c), 10u); \
} while (0)

#define JJJ(a, b, c, d, e, x, s) do { \
    (a) += F5((b), (c), (d)) + (x) + 0x50A28BE6u; \
    (a) = rotate((a), (uint)(s)) + (e); \
    (c) = rotate((c), 10u); \
} while (0)

#define SWAP(u, v) do { uint _t = (u); (u) = (v); (v) = _t; } while (0)

static inline uint hex_char(uint nibble) {
    return nibble + (nibble < 10u ? 48u : 87u);
}

static inline uint bytes2_to_hex_u32(uint b0, uint b1) {
    uint c0 = hex_char((b0 >> 4) & 0xFu);
    uint c1 = hex_char(b0 & 0xFu);
    uint c2 = hex_char((b1 >> 4) & 0xFu);
    uint c3 = hex_char(b1 & 0xFu);
    return c0 | (c1 << 8) | (c2 << 16) | (c3 << 24);
}

static inline uint ripemd320_32hex_last32(
    uint x0, uint x1, uint x2, uint x3, uint x4, uint x5, uint x_val
) {
    uint x6 = bytes2_to_hex_u32(x_val & 0xFFu, (x_val >> 8) & 0xFFu);
    uint x7 = bytes2_to_hex_u32((x_val >> 16) & 0xFFu, (x_val >> 24) & 0xFFu);
    const uint x8 = 0x00000080u;
    const uint x14 = 0x00000100u;

    uint a = 0x67452301u, b = 0xEFCDAB89u, c = 0x98BADCFEu, d = 0x10325476u, e = 0xC3D2E1F0u;
    uint aa = 0x76543210u, bb = 0xFEDCBA98u, cc = 0x89ABCDEFu, dd = 0x01234567u, ee = 0x3C2D1E0Fu;

    FF(a, b, c, d, e, x0, 11);
    FF(e, a, b, c, d, x1, 14);
    FF(d, e, a, b, c, x2, 15);
    FF(c, d, e, a, b, x3, 12);
    FF(b, c, d, e, a, x4, 5);
    FF(a, b, c, d, e, x5, 8);
    FF(e, a, b, c, d, x6, 7);
    FF(d, e, a, b, c, x7, 9);
    FF(c, d, e, a, b, x8, 11);
    FF(b, c, d, e, a, 0u, 13);
    FF(a, b, c, d, e, 0u, 14);
    FF(e, a, b, c, d, 0u, 15);
    FF(d, e, a, b, c, 0u, 6);
    FF(c, d, e, a, b, 0u, 7);
    FF(b, c, d, e, a, x14, 9);
    FF(a, b, c, d, e, 0u, 8);

    JJJ(aa, bb, cc, dd, ee, x5, 8);
    JJJ(ee, aa, bb, cc, dd, x14, 9);
    JJJ(dd, ee, aa, bb, cc, x7, 9);
    JJJ(cc, dd, ee, aa, bb, x0, 11);
    JJJ(bb, cc, dd, ee, aa, 0u, 13);
    JJJ(aa, bb, cc, dd, ee, x2, 15);
    JJJ(ee, aa, bb, cc, dd, 0u, 15);
    JJJ(dd, ee, aa, bb, cc, x4, 5);
    JJJ(cc, dd, ee, aa, bb, 0u, 7);
    JJJ(bb, cc, dd, ee, aa, x6, 7);
    JJJ(aa, bb, cc, dd, ee, 0u, 8);
    JJJ(ee, aa, bb, cc, dd, x8, 11);
    JJJ(dd, ee, aa, bb, cc, x1, 14);
    JJJ(cc, dd, ee, aa, bb, 0u, 14);
    JJJ(bb, cc, dd, ee, aa, x3, 12);
    JJJ(aa, bb, cc, dd, ee, 0u, 6);

    SWAP(a, aa);

    GG(e, a, b, c, d, x7, 7);
    GG(d, e, a, b, c, x4, 6);
    GG(c, d, e, a, b, 0u, 8);
    GG(b, c, d, e, a, x1, 13);
    GG(a, b, c, d, e, 0u, 11);
    GG(e, a, b, c, d, x6, 9);
    GG(d, e, a, b, c, 0u, 7);
    GG(c, d, e, a, b, x3, 15);
    GG(b, c, d, e, a, 0u, 7);
    GG(a, b, c, d, e, x0, 12);
    GG(e, a, b, c, d, 0u, 15);
    GG(d, e, a, b, c, x5, 9);
    GG(c, d, e, a, b, x2, 11);
    GG(b, c, d, e, a, x14, 7);
    GG(a, b, c, d, e, 0u, 13);
    GG(e, a, b, c, d, x8, 12);

    III(ee, aa, bb, cc, dd, x6, 9);
    III(dd, ee, aa, bb, cc, 0u, 13);
    III(cc, dd, ee, aa, bb, x3, 15);
    III(bb, cc, dd, ee, aa, x7, 7);
    III(aa, bb, cc, dd, ee, x0, 12);
    III(ee, aa, bb, cc, dd, 0u, 8);
    III(dd, ee, aa, bb, cc, x5, 9);
    III(cc, dd, ee, aa, bb, 0u, 11);
    III(bb, cc, dd, ee, aa, x14, 7);
    III(aa, bb, cc, dd, ee, 0u, 7);
    III(ee, aa, bb, cc, dd, x8, 12);
    III(dd, ee, aa, bb, cc, 0u, 7);
    III(cc, dd, ee, aa, bb, x4, 6);
    III(bb, cc, dd, ee, aa, 0u, 15);
    III(aa, bb, cc, dd, ee, x1, 13);
    III(ee, aa, bb, cc, dd, x2, 11);

    SWAP(b, bb);

    HH(d, e, a, b, c, x3, 11);
    HH(c, d, e, a, b, 0u, 13);
    HH(b, c, d, e, a, x14, 6);
    HH(a, b, c, d, e, x4, 7);
    HH(e, a, b, c, d, 0u, 14);
    HH(d, e, a, b, c, 0u, 9);
    HH(c, d, e, a, b, x8, 13);
    HH(b, c, d, e, a, x1, 15);
    HH(a, b, c, d, e, x2, 14);
    HH(e, a, b, c, d, x7, 8);
    HH(d, e, a, b, c, x0, 13);
    HH(c, d, e, a, b, x6, 6);
    HH(b, c, d, e, a, 0u, 5);
    HH(a, b, c, d, e, 0u, 12);
    HH(e, a, b, c, d, x5, 7);
    HH(d, e, a, b, c, 0u, 5);

    HHH(dd, ee, aa, bb, cc, 0u, 9);
    HHH(cc, dd, ee, aa, bb, x5, 7);
    HHH(bb, cc, dd, ee, aa, x1, 15);
    HHH(aa, bb, cc, dd, ee, x3, 11);
    HHH(ee, aa, bb, cc, dd, x7, 8);
    HHH(dd, ee, aa, bb, cc, x14, 6);
    HHH(cc, dd, ee, aa, bb, x6, 6);
    HHH(bb, cc, dd, ee, aa, 0u, 14);
    HHH(aa, bb, cc, dd, ee, 0u, 12);
    HHH(ee, aa, bb, cc, dd, x8, 13);
    HHH(dd, ee, aa, bb, cc, 0u, 5);
    HHH(cc, dd, ee, aa, bb, x2, 14);
    HHH(bb, cc, dd, ee, aa, 0u, 13);
    HHH(aa, bb, cc, dd, ee, x0, 13);
    HHH(ee, aa, bb, cc, dd, x4, 7);
    HHH(dd, ee, aa, bb, cc, 0u, 5);

    SWAP(c, cc);

    II(c, d, e, a, b, x1, 11);
    II(b, c, d, e, a, 0u, 12);
    II(a, b, c, d, e, 0u, 14);
    II(e, a, b, c, d, 0u, 15);
    II(d, e, a, b, c, x0, 14);
    II(c, d, e, a, b, x8, 15);
    II(b, c, d, e, a, 0u, 9);
    II(a, b, c, d, e, x4, 8);
    II(e, a, b, c, d, 0u, 9);
    II(d, e, a, b, c, x3, 14);
    II(c, d, e, a, b, x7, 5);
    II(b, c, d, e, a, 0u, 6);
    II(a, b, c, d, e, x14, 8);
    II(e, a, b, c, d, x5, 6);
    II(d, e, a, b, c, x6, 5);
    II(c, d, e, a, b, x2, 12);

    GGG(cc, dd, ee, aa, bb, x8, 15);
    GGG(bb, cc, dd, ee, aa, x6, 5);
    GGG(aa, bb, cc, dd, ee, x4, 8);
    GGG(ee, aa, bb, cc, dd, x1, 11);
    GGG(dd, ee, aa, bb, cc, x3, 14);
    GGG(cc, dd, ee, aa, bb, 0u, 14);
    GGG(bb, cc, dd, ee, aa, 0u, 6);
    GGG(aa, bb, cc, dd, ee, x0, 14);
    GGG(ee, aa, bb, cc, dd, x5, 6);
    GGG(dd, ee, aa, bb, cc, 0u, 9);
    GGG(cc, dd, ee, aa, bb, x2, 12);
    GGG(bb, cc, dd, ee, aa, 0u, 9);
    GGG(aa, bb, cc, dd, ee, 0u, 12);
    GGG(ee, aa, bb, cc, dd, x7, 5);
    GGG(dd, ee, aa, bb, cc, 0u, 15);
    GGG(cc, dd, ee, aa, bb, x14, 8);

    SWAP(d, dd);

    JJ(b, c, d, e, a, x4, 9);
    JJ(a, b, c, d, e, x0, 15);
    JJ(e, a, b, c, d, x5, 5);
    JJ(d, e, a, b, c, 0u, 11);
    JJ(c, d, e, a, b, x7, 6);
    JJ(b, c, d, e, a, 0u, 8);
    JJ(a, b, c, d, e, x2, 13);
    JJ(e, a, b, c, d, 0u, 12);
    JJ(d, e, a, b, c, x14, 5);
    JJ(c, d, e, a, b, x1, 12);
    JJ(b, c, d, e, a, x3, 13);
    JJ(a, b, c, d, e, x8, 14);
    JJ(e, a, b, c, d, 0u, 11);
    JJ(d, e, a, b, c, x6, 8);
    JJ(c, d, e, a, b, 0u, 5);
    JJ(b, c, d, e, a, 0u, 6);

    FFF(bb, cc, dd, ee, aa, 0u, 8);
    FFF(aa, bb, cc, dd, ee, 0u, 5);
    FFF(ee, aa, bb, cc, dd, 0u, 12);
    FFF(dd, ee, aa, bb, cc, x4, 9);
    FFF(cc, dd, ee, aa, bb, x1, 12);
    FFF(bb, cc, dd, ee, aa, x5, 5);
    FFF(aa, bb, cc, dd, ee, x8, 14);
    FFF(ee, aa, bb, cc, dd, x7, 6);
    FFF(dd, ee, aa, bb, cc, x6, 8);
    FFF(cc, dd, ee, aa, bb, x2, 13);
    FFF(bb, cc, dd, ee, aa, 0u, 6);
    FFF(aa, bb, cc, dd, ee, x14, 5);
    FFF(ee, aa, bb, cc, dd, x0, 15);
    FFF(dd, ee, aa, bb, cc, x3, 13);
    FFF(cc, dd, ee, aa, bb, 0u, 11);
    FFF(bb, cc, dd, ee, aa, 0u, 11);

    SWAP(e, ee);

    return 0x3C2D1E0Fu + ee;
}

static inline long binary_search_u32(__global const uint *arr, ulong start, ulong end, uint key) {
    ulong lo = start;
    ulong hi = end;
    while (lo < hi) {
        ulong mid = lo + ((hi - lo) >> 1);
        uint val = arr[mid];
        if (val == key) {
            return (long)(mid - start);
        }
        if (val < key) {
            lo = mid + 1ul;
        } else {
            hi = mid;
        }
    }
    return -1L;
}

__kernel void build_chains_single_r(
    __global const uint *x0_in,
    __global uint *xL_out,
    const uint r0,
    const uint r1,
    const uint r2,
    const uint r3,
    const uint r4,
    const uint r5,
    const uint L,
    const uint count
) {
    uint gid = get_global_id(0);
    if (gid >= count) return;
    uint x = x0_in[gid];
    for (uint j = 0u; j < L; ++j) {
        x = ripemd320_32hex_last32(r0, r1, r2, r3, r4, r5, x);
    }
    xL_out[gid] = x;
}

static inline uint splitmix32(ulong s) {
    s += 0x9E3779B97F4A7C15ul;
    ulong z = s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ul;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBul;
    return (uint)((z ^ (z >> 31)) & 0xFFFFFFFFul);
}

__kernel void build_chains_multi_r(
    __global uint *x0_out,
    __global uint *xL_out,
    __global const uint *r_hex_words,
    const ulong seed,
    const uint K_per_table,
    const uint L,
    const uint total_chains
) {
    uint gid = get_global_id(0);
    if (gid >= total_chains) return;
    uint table_idx = gid / K_per_table;
    uint off = table_idx * 6u;
    uint r0 = r_hex_words[off];
    uint r1 = r_hex_words[off + 1u];
    uint r2 = r_hex_words[off + 2u];
    uint r3 = r_hex_words[off + 3u];
    uint r4 = r_hex_words[off + 4u];
    uint r5 = r_hex_words[off + 5u];
    uint x0 = splitmix32(seed ^ ((ulong)(gid + 1u) * 0xD1B54A32D192ED03ul));
    uint x = x0;
    for (uint j = 0u; j < L; ++j) {
        x = ripemd320_32hex_last32(r0, r1, r2, r3, r4, r5, x);
    }
    x0_out[gid] = x0;
    xL_out[gid] = x;
}

__kernel void build_bitset_kernel(
    __global const uint *keys,
    const ulong table_size,
    __global uint *bitset,
    const uint bit_mask
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= table_size) return;
    uint idx = keys[gid] & bit_mask;
    atomic_or(&bitset[idx >> 5], 1u << (idx & 31u));
}

__kernel void search_single_probe_kernel(
    __global uint *y_state,
    __global const uint *keys,
    __global const uint *values,
    const ulong table_size,
    __global const uint *bitset,
    const uint bit_mask,
    const uint r0,
    const uint r1,
    const uint r2,
    const uint r3,
    const uint r4,
    const uint r5,
    const uint j_start,
    const uint j_end,
    const uint L,
    const uint num_targets,
    __global const uint *best_step,
    __global uint *cand_count,
    __global uint *cand_gid,
    __global uint *cand_x0,
    __global uint *cand_j,
    const uint max_cands
) {
    uint gid = get_global_id(0);
    if (gid >= num_targets) return;
    if (best_step[gid] <= L) return;

    uint y = y_state[gid];

    for (uint j = j_start; j <= j_end; ++j) {
        uint bit_idx = y & bit_mask;
        if ((bitset[bit_idx >> 5] & (1u << (bit_idx & 31u))) != 0u) {
            long pos = binary_search_u32(keys, 0ul, table_size, y);
            if (pos >= 0L) {
                uint slot = atomic_inc(cand_count);
                if (slot < max_cands) {
                    cand_gid[slot] = gid;
                    cand_x0[slot] = values[(ulong)pos];
                    cand_j[slot] = j;
                }
            }
        }
        if (j < L) {
            y = ripemd320_32hex_last32(r0, r1, r2, r3, r4, r5, y);
        }
    }
    y_state[gid] = y;
}

__kernel void verify_single_candidates_kernel(
    __global const uint *targets,
    __global const uint *cand_gid,
    __global const uint *cand_x0,
    __global const uint *cand_j,
    const uint cand_offset,
    const uint cand_batch,
    const uint r0,
    const uint r1,
    const uint r2,
    const uint r3,
    const uint r4,
    const uint r5,
    const uint L,
    __global uint *best_step,
    __global uint *found_x
) {
    uint local_id = get_global_id(0);
    if (local_id >= cand_batch) return;
    uint cid = cand_offset + local_id;

    uint gid = cand_gid[cid];
    uint j = cand_j[cid];
    if (j >= best_step[gid]) return;

    uint target_h = targets[gid];
    uint x = cand_x0[cid];
    uint steps = L - j;
    for (uint m = 0u; m < steps; ++m) {
        x = ripemd320_32hex_last32(r0, r1, r2, r3, r4, r5, x);
    }
    if (ripemd320_32hex_last32(r0, r1, r2, r3, r4, r5, x) == target_h) {
        if (atomic_cmpxchg(&best_step[gid], L + 1u, j) == (L + 1u)) {
            found_x[gid] = x;
        }
    }
}

__kernel void search_multi_probe_kernel(
    __global const uint *targets,
    __global uint *y_state,
    __global const uint *active_b,
    const uint active_count,
    const uint b_stride,
    __global const uint *keys,
    __global const uint *values,
    __global const ulong *offsets,
    __global const uint *bitset,
    const uint bit_mask,
    __global const uint *r_hex_words,
    const uint num_tables,
    const uint j_start,
    const uint j_end,
    const uint L,
    __global uint *cand_count,
    __global uint *cand_b,
    __global uint *cand_t,
    __global uint *cand_x0,
    __global uint *cand_j,
    const uint max_cands
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)active_count * (ulong)num_tables;
    if (gid >= total) return;

    uint local_t = (uint)(gid / (ulong)active_count);
    uint a_idx = (uint)(gid % (ulong)active_count);
    uint b = active_b[a_idx];
    ulong y_idx = (ulong)local_t * (ulong)b_stride + (ulong)b;

    uint y = (j_start == 1u) ? targets[b] : y_state[y_idx];
    ulong start = offsets[local_t];
    ulong end = offsets[local_t + 1u];

    uint off = local_t * 6u;
    uint r0 = r_hex_words[off];
    uint r1 = r_hex_words[off + 1u];
    uint r2 = r_hex_words[off + 2u];
    uint r3 = r_hex_words[off + 3u];
    uint r4 = r_hex_words[off + 4u];
    uint r5 = r_hex_words[off + 5u];

    for (uint j = j_start; j <= j_end; ++j) {
        uint bit_idx = y & bit_mask;
        if ((bitset[bit_idx >> 5] & (1u << (bit_idx & 31u))) != 0u) {
            long pos = binary_search_u32(keys, start, end, y);
            if (pos >= 0L) {
                uint slot = atomic_inc(cand_count);
                if (slot < max_cands) {
                    cand_b[slot] = b;
                    cand_t[slot] = local_t;
                    cand_x0[slot] = values[start + (ulong)pos];
                    cand_j[slot] = j;
                }
            }
        }
        if (j < L) {
            y = ripemd320_32hex_last32(r0, r1, r2, r3, r4, r5, y);
        }
    }
    y_state[y_idx] = y;
}

__kernel void verify_multi_candidates_kernel(
    __global const uint *targets,
    __global const uint *r_hex_words,
    __global const uint *cand_b,
    __global const uint *cand_t,
    __global const uint *cand_x0,
    __global const uint *cand_j,
    const uint cand_offset,
    const uint cand_batch,
    const uint table_base_idx,
    const uint L,
    __global int *found_flags,
    __global uint *found_table,
    __global uint *found_x
) {
    uint local_id = get_global_id(0);
    if (local_id >= cand_batch) return;
    uint cid = cand_offset + local_id;

    uint b = cand_b[cid];
    if (found_flags[b] != 0) return;

    uint j = cand_j[cid];
    uint local_t = cand_t[cid];
    uint off = local_t * 6u;
    uint r0 = r_hex_words[off];
    uint r1 = r_hex_words[off + 1u];
    uint r2 = r_hex_words[off + 2u];
    uint r3 = r_hex_words[off + 3u];
    uint r4 = r_hex_words[off + 4u];
    uint r5 = r_hex_words[off + 5u];

    uint target_h = targets[b];
    uint x = cand_x0[cid];
    uint steps = L - j;
    for (uint m = 0u; m < steps; ++m) {
        x = ripemd320_32hex_last32(r0, r1, r2, r3, r4, r5, x);
    }
    if (ripemd320_32hex_last32(r0, r1, r2, r3, r4, r5, x) == target_h) {
        if (atomic_cmpxchg(&found_flags[b], 0, 1) == 0) {
            found_table[b] = table_base_idx + local_t;
            found_x[b] = x;
        }
    }
}
"""


def _safe_release(*buffers: Optional[cl.Buffer]) -> None:
    for buf in buffers:
        if buf is not None:
            try:
                buf.release()
            except Exception:
                pass

def bytes_to_u32(b: bytes) -> int:
    return struct.unpack("<I", b)[0]


def u32_to_bytes(v: int) -> bytes:
    return struct.pack("<I", v)


class RedundancyFunction:
    __slots__ = ("r", "r_hex_words")

    def __init__(self, r: Optional[bytes] = None) -> None:
        if r is None:
            r = os.urandom(REDUNDANCY_PREFIX_BYTES)
        if not isinstance(r, bytes) or len(r) != REDUNDANCY_PREFIX_BYTES:
            raise ValueError(
                f"Вектор r повинен бути bytes довжиною {REDUNDANCY_PREFIX_BYTES} байтів (96 бітів)."
            )
        self.r: bytes = r
        self.r_hex_words: tuple[int, int, int, int, int, int] = struct.unpack(
            "<6I", r.hex().encode("ascii")
        )

    def __call__(self, x: bytes) -> bytes:
        return self.r + x

    def __repr__(self) -> str:
        return f"RedundancyFunction(r=0x{self.r.hex()})"


class CompactTable:
    __slots__ = ("keys", "values")

    def __init__(self, keys: np.ndarray, values: np.ndarray) -> None:
        self.keys: np.ndarray = keys
        self.values: np.ndarray = values

    def __len__(self) -> int:
        return int(self.keys.size)


class WindowsOpenCLEngine:
    def __init__(
        self,
        audit_fn: AuditCallback = None,
        device_filter: Optional[str] = None,
    ) -> None:
        self.device = self._select_gpu(device_filter=device_filter)
        self.is_discrete = not bool(getattr(self.device, "host_unified_memory", True))
        self.ctx = cl.Context([self.device])
        self.queue = cl.CommandQueue(self.ctx)
        self.prg = cl.Program(self.ctx, OPENCL_KERNEL_SRC).build()
        self.knl_build_single = cl.Kernel(self.prg, "build_chains_single_r")
        self.knl_build_multi = cl.Kernel(self.prg, "build_chains_multi_r")
        self.knl_build_bitset = cl.Kernel(self.prg, "build_bitset_kernel")
        self.knl_search_single_probe = cl.Kernel(self.prg, "search_single_probe_kernel")
        self.knl_verify_single_cands = cl.Kernel(self.prg, "verify_single_candidates_kernel")
        self.knl_search_multi_probe = cl.Kernel(self.prg, "search_multi_probe_kernel")
        self.knl_verify_multi_cands = cl.Kernel(self.prg, "verify_multi_candidates_kernel")
        self.max_alloc_bytes = int(self.device.max_mem_alloc_size)
        self.global_mem_bytes = int(self.device.global_mem_size)

        if audit_fn:
            gpu_kind = "дискретний" if self.is_discrete else "інтегрований"
            audit_fn(
                f"[OpenCL-Win] Пристрій: {self.device.name.strip()} ({gpu_kind}, "
                f"платформа: {self.device.platform.name.strip()}, "
                f"CU={self.device.max_compute_units}, "
                f"global_mem={self.global_mem_bytes / (1024**3):.2f} ГБ, "
                f"max_alloc={self.max_alloc_bytes / (1024**3):.2f} ГБ)"
            )

    @staticmethod
    def list_gpu_devices() -> list[cl.Device]:
        gpu_devices: list[cl.Device] = []
        for platform in cl.get_platforms():
            try:
                devices = platform.get_devices(device_type=cl.device_type.GPU)
                gpu_devices.extend(devices)
            except cl.LogicError:
                continue
        return gpu_devices

    @classmethod
    def _select_gpu(cls, device_filter: Optional[str] = None) -> cl.Device:
        gpu_devices = cls.list_gpu_devices()
        if not gpu_devices:
            raise RuntimeError(
                "Не знайдено жодного OpenCL GPU-пристрою на Windows. "
                "Перевірте драйвер відеокарти (NVIDIA / AMD / Intel)."
            )

        if device_filter:
            filt = device_filter.strip()
            if filt.isdigit():
                idx = int(filt)
                if 0 <= idx < len(gpu_devices):
                    return gpu_devices[idx]
                raise RuntimeError(
                    f"Індекс GPU {idx} поза межами (знайдено {len(gpu_devices)} GPU)."
                )
            filt_l = filt.lower()
            for dev in gpu_devices:
                haystack = f"{dev.name} {dev.vendor} {dev.platform.name}".lower()
                if filt_l in haystack:
                    return dev
            available = ", ".join(f"[{i}] {d.name.strip()}" for i, d in enumerate(gpu_devices))
            raise RuntimeError(
                f"GPU за фільтром '{device_filter}' не знайдено. Доступні: {available}"
            )

        gpu_devices.sort(
            key=lambda d: (
                not bool(getattr(d, "host_unified_memory", True)),
                int(d.global_mem_size),
                int(d.max_compute_units),
            ),
            reverse=True,
        )
        return gpu_devices[0]


WindowsIntelOpenCLEngine = WindowsOpenCLEngine


def _pack_unique_sorted(xL: np.ndarray, x0: np.ndarray) -> CompactTable:
    order = np.argsort(xL, kind="quicksort")
    xL_sorted = xL[order]
    x0_sorted = x0[order]
    if xL_sorted.size == 0:
        return CompactTable(xL_sorted, x0_sorted)
    mask = np.empty(xL_sorted.size, dtype=np.bool_)
    mask[0] = True
    mask[1:] = xL_sorted[1:] != xL_sorted[:-1]
    return CompactTable(
        np.ascontiguousarray(xL_sorted[mask], dtype=np.uint32),
        np.ascontiguousarray(x0_sorted[mask], dtype=np.uint32),
    )


def _tdr_safe_chunk(L: int, max_chunk: int, is_discrete: bool = True) -> int:
    target_hashes_per_launch = (1 << 29) if is_discrete else (1 << 27)
    safe = max(4096, target_hashes_per_launch // max(1, L))
    return min(max_chunk, safe)


def build_table_gpu(
    engine: WindowsOpenCLEngine,
    K: int,
    L: int,
    R: RedundancyFunction,
    audit_fn: AuditCallback = None,
    max_chunk_size: int = 1 << 19,
) -> CompactTable:
    t0 = time.perf_counter()
    chunk_size = _tdr_safe_chunk(L, max_chunk_size, is_discrete=engine.is_discrete)
    if audit_fn:
        audit_fn(
            f"[build_table_gpu] Старт побудови таблиці на GPU (Windows): "
            f"K={K}, L={L}, R={R}, chunk_size={chunk_size}"
        )

    x0_all = np.frombuffer(os.urandom(K * HASH_BYTES), dtype=np.uint32).copy()
    xL_all = np.empty(K, dtype=np.uint32)

    r0, r1, r2, r3, r4, r5 = (np.uint32(w) for w in R.r_hex_words)
    mf = cl.mem_flags
    num_chunks = (K + chunk_size - 1) // chunk_size
    log_step = max(1, num_chunks // 4)
    alloc_count = min(K, chunk_size)

    buf_x0 = buf_xL = None
    try:
        buf_x0 = cl.Buffer(engine.ctx, mf.READ_ONLY, alloc_count * 4)
        buf_xL = cl.Buffer(engine.ctx, mf.WRITE_ONLY, alloc_count * 4)

        for chunk_idx in range(num_chunks):
            start = chunk_idx * chunk_size
            end = min(K, start + chunk_size)
            count = end - start

            x0_slice = np.ascontiguousarray(x0_all[start:end])
            xL_slice = np.empty(count, dtype=np.uint32)

            cl.enqueue_copy(engine.queue, buf_x0, x0_slice, is_blocking=False)
            engine.knl_build_single(
                engine.queue,
                (count,),
                None,
                buf_x0,
                buf_xL,
                r0,
                r1,
                r2,
                r3,
                r4,
                r5,
                np.uint32(L),
                np.uint32(count),
            )
            cl.enqueue_copy(engine.queue, xL_slice, buf_xL, is_blocking=False).wait()
            xL_all[start:end] = xL_slice

            if audit_fn and (chunk_idx + 1 == num_chunks or (chunk_idx + 1) % log_step == 0):
                pct = (chunk_idx + 1) / num_chunks * 100.0
                audit_fn(
                    f"[build_table_gpu] Прогрес побудови: {end}/{K} ланцюгів ({pct:.1f}%)"
                )
    finally:
        _safe_release(buf_x0, buf_xL)

    table = _pack_unique_sorted(xL_all, x0_all)
    elapsed = time.perf_counter() - t0
    if audit_fn:
        audit_fn(
            f"[build_table_gpu] Завершено побудову таблиці: K={K}, L={L}, "
            f"унікальних записів={len(table)} ({len(table) / K * 100:.2f}% від K), "
            f"час={elapsed:.2f} с"
        )
    return table


def _pack_batch_tables(
    xL_batch: np.ndarray, x0_batch: np.ndarray, K: int, batch_tables: int
) -> list[CompactTable]:
    out: list[CompactTable] = []
    for local_t in range(batch_tables):
        off = local_t * K
        out.append(_pack_unique_sorted(xL_batch[off : off + K], x0_batch[off : off + K]))
    return out


def build_multiple_tables_gpu(
    engine: WindowsOpenCLEngine,
    K: int,
    L: int,
    R_list: list[RedundancyFunction],
    audit_fn: AuditCallback = None,
    max_chains_per_dispatch: int = 1 << 19,
) -> list[CompactTable]:
    if len(R_list) != K:
        raise ValueError(f"Очікується {K} функцій надлишковості, отримано {len(R_list)}.")

    t0 = time.perf_counter()
    safe_chains = _tdr_safe_chunk(L, max_chains_per_dispatch, is_discrete=engine.is_discrete)
    if audit_fn:
        audit_fn(
            f"[build_multiple_tables_gpu] Старт побудови {K} таблиць по {K} ланцюгів "
            f"довжини L={L} на GPU (Windows, chains_per_dispatch={safe_chains})"
        )

    tables: list[CompactTable] = []
    mf = cl.mem_flags
    log_step = max(1, K // 10)
    next_log = log_step

    if K > safe_chains:
        for t_idx in range(K):
            tables.append(
                build_table_gpu(
                    engine, K, L, R_list[t_idx], audit_fn=None, max_chunk_size=safe_chains
                )
            )
            if audit_fn and (len(tables) >= next_log or len(tables) == K):
                audit_fn(
                    f"[build_multiple_tables_gpu] Побудовано {len(tables)}/{K} таблиць "
                    f"({len(tables) / K * 100:.1f}%)"
                )
                while next_log <= len(tables):
                    next_log += log_step
    else:
        tables_per_batch = max(1, safe_chains // K)
        max_total_chains = tables_per_batch * K
        buf_x0 = buf_xL = buf_r = None
        futures = []
        try:
            buf_x0 = cl.Buffer(engine.ctx, mf.WRITE_ONLY, max_total_chains * 4)
            buf_xL = cl.Buffer(engine.ctx, mf.WRITE_ONLY, max_total_chains * 4)
            buf_r = cl.Buffer(engine.ctx, mf.READ_ONLY, tables_per_batch * 6 * 4)

            max_workers = min(4, os.cpu_count() or 2)
            max_pending = max_workers * 2
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                for batch_start in range(0, K, tables_per_batch):
                    batch_end = min(K, batch_start + tables_per_batch)
                    batch_tables = batch_end - batch_start
                    total_chains = batch_tables * K

                    x0_batch = np.empty(total_chains, dtype=np.uint32)
                    xL_batch = np.empty(total_chains, dtype=np.uint32)
                    r_hex_words = np.array(
                        [w for rf in R_list[batch_start:batch_end] for w in rf.r_hex_words],
                        dtype=np.uint32,
                    )
                    seed = np.uint64(int.from_bytes(os.urandom(8), "little"))

                    cl.enqueue_copy(engine.queue, buf_r, r_hex_words, is_blocking=False)
                    engine.knl_build_multi(
                        engine.queue,
                        (total_chains,),
                        None,
                        buf_x0,
                        buf_xL,
                        buf_r,
                        seed,
                        np.uint32(K),
                        np.uint32(L),
                        np.uint32(total_chains),
                    )
                    cl.enqueue_copy(engine.queue, x0_batch, buf_x0, is_blocking=False)
                    cl.enqueue_copy(engine.queue, xL_batch, buf_xL, is_blocking=False).wait()

                    futures.append(
                        executor.submit(_pack_batch_tables, xL_batch, x0_batch, K, batch_tables)
                    )

                    while futures and (len(futures) >= max_pending or futures[0].done()):
                        tables.extend(futures.pop(0).result())
                        if audit_fn and (len(tables) >= next_log or len(tables) == K):
                            audit_fn(
                                f"[build_multiple_tables_gpu] Побудовано {len(tables)}/{K} таблиць "
                                f"({len(tables) / K * 100:.1f}%)"
                            )
                            while next_log <= len(tables):
                                next_log += log_step

                for fut in futures:
                    tables.extend(fut.result())
                    if audit_fn and (len(tables) >= next_log or len(tables) == K):
                        audit_fn(
                            f"[build_multiple_tables_gpu] Побудовано {len(tables)}/{K} таблиць "
                            f"({len(tables) / K * 100:.1f}%)"
                        )
                        while next_log <= len(tables):
                            next_log += log_step
        finally:
            _safe_release(buf_x0, buf_xL, buf_r)

    elapsed = time.perf_counter() - t0
    avg_unique = sum(len(t) for t in tables) / K if K else 0.0
    if audit_fn:
        audit_fn(
            f"[build_multiple_tables_gpu] Завершено побудову {K} таблиць: "
            f"середня кількість унікальних записів у таблиці={avg_unique:.1f}, "
            f"час={elapsed:.2f} с"
        )
    return tables


def _clamp_bitset_bits(engine: WindowsOpenCLEngine, requested_bits: int) -> int:
    bits = max(20, min(32, int(requested_bits)))
    max_bitset_bytes = min(engine.max_alloc_bytes, max(128 * 1024 * 1024, engine.global_mem_bytes // 4))
    while bits > 20 and (1 << (bits - 3)) > max_bitset_bytes:
        bits -= 1
    return bits


def find_preimages_single_gpu(
    engine: WindowsOpenCLEngine,
    targets: list[bytes],
    L: int,
    R: RedundancyFunction,
    table: CompactTable,
    target_chunk: int = 10000,
    step_chunk: int = 128,
    bitset_bits: int = 32,
) -> list[tuple[Optional[bytes], int]]:
    num_targets = len(targets)
    table_size = len(table)
    if num_targets == 0:
        return []
    if table_size == 0:
        return [(None, L) for _ in range(num_targets)]

    targets_u32_all = np.array([bytes_to_u32(h) for h in targets], dtype=np.uint32)
    mf = cl.mem_flags
    r0, r1, r2, r3, r4, r5 = (np.uint32(w) for w in R.r_hex_words)
    r_bytes = R.r
    results: list[tuple[Optional[bytes], int]] = []

    max_bitset_log2 = _clamp_bitset_bits(engine, bitset_bits)
    bits_log2 = min(max_bitset_log2, max(20, int(table_size).bit_length() + 4))
    bit_mask = np.uint32((1 << bits_log2) - 1)
    bitset_bytes = 1 << (bits_log2 - 3)

    buf_keys = buf_vals = buf_bitset = None
    try:
        buf_keys = cl.Buffer(engine.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=table.keys)
        buf_vals = cl.Buffer(engine.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=table.values)
        buf_bitset = cl.Buffer(engine.ctx, mf.READ_WRITE, bitset_bytes)
        cl.enqueue_fill_buffer(engine.queue, buf_bitset, np.uint32(0), 0, bitset_bytes)

        engine.knl_build_bitset(
            engine.queue,
            (table_size,),
            None,
            buf_keys,
            np.uint64(table_size),
            buf_bitset,
            bit_mask,
        )
        engine.queue.finish()

        verify_budget = (1 << 26) if engine.is_discrete else (1 << 24)
        verify_chunk = max(1024, verify_budget // max(1, L))
        zero_count = np.zeros(1, dtype=np.uint32)
        cand_count_host = np.zeros(1, dtype=np.uint32)

        for start in range(0, num_targets, target_chunk):
            end = min(num_targets, start + target_chunk)
            count = end - start
            t_slice = np.ascontiguousarray(targets_u32_all[start:end])
            y_init = t_slice.copy()
            best_step = np.full(count, L + 1, dtype=np.uint32)
            found_x = np.zeros(count, dtype=np.uint32)
            step_budget = (1 << 21) if engine.is_discrete else (1 << 17)
            safe_step = max(1, min(step_chunk, step_budget // max(1, count)))
            max_cands = max(65536, count * safe_step)

            buf_targets = buf_y = buf_best = buf_x = None
            buf_ccnt = buf_cgid = buf_cx0 = buf_cj = None
            try:
                buf_targets = cl.Buffer(engine.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=t_slice)
                buf_y = cl.Buffer(engine.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=y_init)
                buf_best = cl.Buffer(engine.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=best_step)
                buf_x = cl.Buffer(engine.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=found_x)
                buf_ccnt = cl.Buffer(engine.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=zero_count)
                buf_cgid = cl.Buffer(engine.ctx, mf.READ_WRITE, max_cands * 4)
                buf_cx0 = cl.Buffer(engine.ctx, mf.READ_WRITE, max_cands * 4)
                buf_cj = cl.Buffer(engine.ctx, mf.READ_WRITE, max_cands * 4)

                for j_start in range(1, L + 1, safe_step):
                    j_end = min(L, j_start + safe_step - 1)
                    cl.enqueue_copy(engine.queue, buf_ccnt, zero_count, is_blocking=False)
                    engine.knl_search_single_probe(
                        engine.queue,
                        (count,),
                        None,
                        buf_y,
                        buf_keys,
                        buf_vals,
                        np.uint64(table_size),
                        buf_bitset,
                        bit_mask,
                        r0,
                        r1,
                        r2,
                        r3,
                        r4,
                        r5,
                        np.uint32(j_start),
                        np.uint32(j_end),
                        np.uint32(L),
                        np.uint32(count),
                        buf_best,
                        buf_ccnt,
                        buf_cgid,
                        buf_cx0,
                        buf_cj,
                        np.uint32(max_cands),
                    )
                    cl.enqueue_copy(engine.queue, cand_count_host, buf_ccnt, is_blocking=False).wait()

                    raw_cands = int(cand_count_host[0])
                    if raw_cands > max_cands:
                        raise RuntimeError(
                            f"Переповнення буфера кандидатів Етапу 1: {raw_cands} > {max_cands}"
                        )
                    n_cands = raw_cands
                    if n_cands > 0:
                        for c_off in range(0, n_cands, verify_chunk):
                            c_batch = min(verify_chunk, n_cands - c_off)
                            engine.knl_verify_single_cands(
                                engine.queue,
                                (c_batch,),
                                None,
                                buf_targets,
                                buf_cgid,
                                buf_cx0,
                                buf_cj,
                                np.uint32(c_off),
                                np.uint32(c_batch),
                                r0,
                                r1,
                                r2,
                                r3,
                                r4,
                                r5,
                                np.uint32(L),
                                buf_best,
                                buf_x,
                            )
                            engine.queue.finish()

                cl.enqueue_copy(engine.queue, best_step, buf_best, is_blocking=False)
                cl.enqueue_copy(engine.queue, found_x, buf_x, is_blocking=False).wait()
            finally:
                _safe_release(
                    buf_targets, buf_y, buf_best, buf_x, buf_ccnt, buf_cgid, buf_cx0, buf_cj
                )

            for i in range(count):
                st = int(best_step[i])
                if st <= L:
                    results.append((r_bytes + u32_to_bytes(int(found_x[i])), st))
                else:
                    results.append((None, L))
    finally:
        _safe_release(buf_keys, buf_vals, buf_bitset)

    return results


def _group_tables_for_gpu(
    tables: list[CompactTable], max_pair_bytes: int
) -> list[tuple[int, int]]:
    limit_entries = max(1, max_pair_bytes // 8)
    groups: list[tuple[int, int]] = []
    start = 0
    cur_entries = 0
    for i, tbl in enumerate(tables):
        sz = len(tbl)
        if cur_entries > 0 and cur_entries + sz > limit_entries:
            groups.append((start, i))
            start = i
            cur_entries = sz
        else:
            cur_entries += sz
    if start < len(tables):
        groups.append((start, len(tables)))
    return groups


def find_preimages_multi_gpu(
    engine: WindowsOpenCLEngine,
    targets: list[bytes],
    L: int,
    R_list: list[RedundancyFunction],
    tables: list[CompactTable],
    audit_fn: AuditCallback = None,
    stage_label: str = "Stage2-WinGPU",
    target_batch_size: int = 128,
    step_chunk: int = 256,
    vram_fraction: float = 0.75,
    bitset_bits: int = 32,
) -> list[Optional[bytes]]:
    num_targets = len(targets)
    if num_targets == 0:
        return []

    max_b = min(target_batch_size, num_targets)
    max_cands = max(262144, min(4_000_000, max_b * 2048))
    max_bitset_log2 = _clamp_bitset_bits(engine, bitset_bits)
    clamped_vram_frac = max(0.1, min(0.95, float(vram_fraction)))
    usable_vram = int(engine.global_mem_bytes * clamped_vram_frac)
    y_state_reserve = min(256 * 1024 * 1024, max_b * max(1, len(tables)) * 4)
    cands_reserve = max_cands * 16
    reserve_bytes = (1 << (max_bitset_log2 - 3)) + y_state_reserve + cands_reserve + 32 * 1024 * 1024
    budget_pair_bytes = max(64 * 1024 * 1024, usable_vram - reserve_bytes)
    single_buf_limit = min(engine.max_alloc_bytes, budget_pair_bytes // 2)
    max_pair_bytes = max(64 * 1024 * 1024, min(single_buf_limit * 2, budget_pair_bytes))
    table_groups = _group_tables_for_gpu(tables, max_pair_bytes)
    mf = cl.mem_flags

    targets_u32_all = np.array([bytes_to_u32(h) for h in targets], dtype=np.uint32)
    found_flags_all = np.zeros(num_targets, dtype=np.int32)
    found_table_all = np.zeros(num_targets, dtype=np.uint32)
    found_x_all = np.zeros(num_targets, dtype=np.uint32)

    num_groups = len(table_groups)
    log_step = max(1, num_targets // 10)
    verify_budget = (1 << 27) if engine.is_discrete else (1 << 25)
    verify_chunk = max(1024, verify_budget // max(1, L))
    zero_count = np.zeros(1, dtype=np.uint32)
    cand_count_host = np.zeros(1, dtype=np.uint32)

    for g_idx, (g_start, g_end) in enumerate(table_groups):
        g_tables = tables[g_start:g_end]
        g_count = g_end - g_start
        keys_cat = np.concatenate([t.keys for t in g_tables])
        vals_cat = np.concatenate([t.values for t in g_tables])
        total_group_keys = int(keys_cat.size)
        if total_group_keys == 0:
            continue

        offsets = np.zeros(g_count + 1, dtype=np.uint64)
        np.cumsum([len(t) for t in g_tables], out=offsets[1:])
        r_hex_words = np.array(
            [w for rf in R_list[g_start:g_end] for w in rf.r_hex_words],
            dtype=np.uint32,
        )

        bits_log2 = min(max_bitset_log2, max(20, int(total_group_keys).bit_length() + 4))
        bit_mask = np.uint32((1 << bits_log2) - 1)
        bitset_bytes = 1 << (bits_log2 - 3)

        next_log = log_step

        buf_keys = buf_vals = buf_offsets = buf_r = buf_bitset = None
        buf_targets = buf_y = buf_active = buf_flags = buf_ftbl = buf_fx = None
        buf_ccnt = buf_cb = buf_ct = buf_cx0 = buf_cj = None
        try:
            buf_keys = cl.Buffer(engine.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=keys_cat)
            buf_vals = cl.Buffer(engine.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=vals_cat)
            buf_offsets = cl.Buffer(engine.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=offsets)
            buf_r = cl.Buffer(engine.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=r_hex_words)
            buf_bitset = cl.Buffer(engine.ctx, mf.READ_WRITE, bitset_bytes)

            cl.enqueue_fill_buffer(engine.queue, buf_bitset, np.uint32(0), 0, bitset_bytes)
            engine.knl_build_bitset(
                engine.queue,
                (total_group_keys,),
                None,
                buf_keys,
                np.uint64(total_group_keys),
                buf_bitset,
                bit_mask,
            )
            engine.queue.finish()

            buf_targets = cl.Buffer(engine.ctx, mf.READ_ONLY, max_b * 4)
            buf_y = cl.Buffer(engine.ctx, mf.READ_WRITE, max_b * g_count * 4)
            buf_active = cl.Buffer(engine.ctx, mf.READ_ONLY, max_b * 4)
            buf_flags = cl.Buffer(engine.ctx, mf.READ_WRITE, max_b * 4)
            buf_ftbl = cl.Buffer(engine.ctx, mf.READ_WRITE, max_b * 4)
            buf_fx = cl.Buffer(engine.ctx, mf.READ_WRITE, max_b * 4)
            buf_ccnt = cl.Buffer(engine.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=zero_count)
            buf_cb = cl.Buffer(engine.ctx, mf.READ_WRITE, max_cands * 4)
            buf_ct = cl.Buffer(engine.ctx, mf.READ_WRITE, max_cands * 4)
            buf_cx0 = cl.Buffer(engine.ctx, mf.READ_WRITE, max_cands * 4)
            buf_cj = cl.Buffer(engine.ctx, mf.READ_WRITE, max_cands * 4)

            for b_start in range(0, num_targets, target_batch_size):
                b_end = min(num_targets, b_start + target_batch_size)
                b_count = b_end - b_start

                batch_flags = np.ascontiguousarray(found_flags_all[b_start:b_end])
                active_b = np.flatnonzero(batch_flags == 0).astype(np.uint32)
                if active_b.size == 0:
                    continue

                batch_targets = np.ascontiguousarray(targets_u32_all[b_start:b_end])
                batch_ftbl = np.ascontiguousarray(found_table_all[b_start:b_end])
                batch_fx = np.ascontiguousarray(found_x_all[b_start:b_end])

                cl.enqueue_copy(engine.queue, buf_targets, batch_targets, is_blocking=False)
                cl.enqueue_copy(engine.queue, buf_active, active_b, is_blocking=False)
                cl.enqueue_copy(engine.queue, buf_flags, batch_flags, is_blocking=False)
                cl.enqueue_copy(engine.queue, buf_ftbl, batch_ftbl, is_blocking=False)
                cl.enqueue_copy(engine.queue, buf_fx, batch_fx, is_blocking=False)

                j_start = 1
                while j_start <= L and active_b.size > 0:
                    active_count = int(active_b.size)
                    total_items = active_count * g_count
                    step_budget = (1 << 26) if engine.is_discrete else (1 << 23)
                    safe_step = max(1, min(step_chunk, step_budget // max(1, total_items)))
                    j_end = min(L, j_start + safe_step - 1)

                    cl.enqueue_copy(engine.queue, buf_ccnt, zero_count, is_blocking=False)
                    engine.knl_search_multi_probe(
                        engine.queue,
                        (total_items,),
                        None,
                        buf_targets,
                        buf_y,
                        buf_active,
                        np.uint32(active_count),
                        np.uint32(b_count),
                        buf_keys,
                        buf_vals,
                        buf_offsets,
                        buf_bitset,
                        bit_mask,
                        buf_r,
                        np.uint32(g_count),
                        np.uint32(j_start),
                        np.uint32(j_end),
                        np.uint32(L),
                        buf_ccnt,
                        buf_cb,
                        buf_ct,
                        buf_cx0,
                        buf_cj,
                        np.uint32(max_cands),
                    )
                    cl.enqueue_copy(engine.queue, cand_count_host, buf_ccnt, is_blocking=False).wait()

                    raw_cands = int(cand_count_host[0])
                    if raw_cands > max_cands and audit_fn:
                        audit_fn(
                            f"[{stage_label}] УВАГА: переповнення буфера кандидатів "
                            f"({raw_cands} > {max_cands}), частина кандидатів обрізана!"
                        )
                    n_cands = min(raw_cands, max_cands)
                    if n_cands > 0:
                        for c_off in range(0, n_cands, verify_chunk):
                            c_batch = min(verify_chunk, n_cands - c_off)
                            engine.knl_verify_multi_cands(
                                engine.queue,
                                (c_batch,),
                                None,
                                buf_targets,
                                buf_r,
                                buf_cb,
                                buf_ct,
                                buf_cx0,
                                buf_cj,
                                np.uint32(c_off),
                                np.uint32(c_batch),
                                np.uint32(g_start),
                                np.uint32(L),
                                buf_flags,
                                buf_ftbl,
                                buf_fx,
                            )
                            engine.queue.finish()

                        cl.enqueue_copy(engine.queue, batch_flags, buf_flags, is_blocking=False).wait()
                        new_active = np.flatnonzero(batch_flags == 0).astype(np.uint32)
                        if new_active.size != active_b.size:
                            active_b = new_active
                            if active_b.size > 0:
                                cl.enqueue_copy(engine.queue, buf_active, active_b, is_blocking=False)

                    j_start = j_end + 1

                cl.enqueue_copy(engine.queue, batch_flags, buf_flags, is_blocking=False)
                cl.enqueue_copy(engine.queue, batch_ftbl, buf_ftbl, is_blocking=False)
                cl.enqueue_copy(engine.queue, batch_fx, buf_fx, is_blocking=False).wait()

                found_flags_all[b_start:b_end] = batch_flags
                found_table_all[b_start:b_end] = batch_ftbl
                found_x_all[b_start:b_end] = batch_fx

                if audit_fn and (b_end >= next_log or b_end == num_targets):
                    found_so_far = int(np.count_nonzero(found_flags_all != 0))
                    pct = b_end / num_targets * 100.0
                    audit_fn(
                        f"[{stage_label}] Група таблиць {g_idx + 1}/{num_groups}, "
                        f"прогрес пошуку: {b_end}/{num_targets} ({pct:.0f}%), "
                        f"знайдено={found_so_far}"
                    )
                    while next_log <= b_end:
                        next_log += log_step
        finally:
            _safe_release(
                buf_keys,
                buf_vals,
                buf_offsets,
                buf_r,
                buf_bitset,
                buf_targets,
                buf_y,
                buf_active,
                buf_flags,
                buf_ftbl,
                buf_fx,
                buf_ccnt,
                buf_cb,
                buf_ct,
                buf_cx0,
                buf_cj,
            )

    results: list[Optional[bytes]] = []
    for i in range(num_targets):
        if found_flags_all[i] != 0:
            t_idx = int(found_table_all[i])
            results.append(R_list[t_idx].r + u32_to_bytes(int(found_x_all[i])))
        else:
            results.append(None)
    return results
