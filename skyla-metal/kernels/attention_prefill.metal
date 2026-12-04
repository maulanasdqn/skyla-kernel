#include <metal_stdlib>
using namespace metal;

#ifndef SPEC_0
#define SPEC_0 2
#endif
#ifndef SPEC_1
#define SPEC_1 0
#endif
#ifndef SPEC_2
#define SPEC_2 0
#endif
#ifndef SPEC_3
#define SPEC_3 0
#endif
#ifndef SPEC_4
#define SPEC_4 256
#endif
constant uint N_REP = SPEC_0;
constant bool K_Q8 = (SPEC_1) != 0;
constant bool V_Q8 = (SPEC_2) != 0;
constant bool GATED = (SPEC_3) != 0;
constant uint CHUNK = SPEC_4;

constant uint D = 128;
constant uint ROWS = 32;
constant uint QT = ROWS / N_REP;
constant uint KT = 32;
constant uint DT = D / 8;
constant uint Q_HEAD = GATED ? 2 * D : D;
constant uint PART = D + 2;

struct Push {
    uint q_off;
    uint part_off;
    uint kc_off;
    uint vc_off;
    uint ks_off;
    uint vs_off;
    uint ctx;
    float scale;
    uint q_stride;
    uint part_stride;
    uint n_split;
};

static inline void load_tile(
    threadgroup half4 *dst,
    const device half *kv,
    const device char *kv8,
    bool q8, uint cache, uint scales, uint row0, uint n, uint t)
{
    for (uint e4 = t; e4 < KT * D / 4; e4 += 128) {
        uint r = e4 / (D / 4);
        half4 x = half4(0.0h);
        if (r < n) {
            uint at = row0 * D + e4 * 4;
            if (q8) {
                char4 b = *(const device char4 *)(kv8 + cache + at);
                x = half4(b) * kv[scales + (row0 + r) * (D / 32) + (e4 * 4 % D) / 32];
            } else {
                x = *(const device half4 *)(kv + cache + at);
            }
        }
        dst[e4] = x;
    }
}

kernel void attention_prefill(
    device float *a            [[buffer(0)]],
    const device uint *ctl     [[buffer(1)]],
    const device half *kv      [[buffer(2)]],
    const device char *kv8     [[buffer(3)]],
    const device half *kvs     [[buffer(4)]],
    constant Push &p           [[buffer(5)]],
    uint3 wg   [[threadgroup_position_in_grid]],
    uint t     [[thread_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]])
{
    uint kvh = wg.x;
    uint q0 = wg.y * QT;
    uint split = wg.z;
    uint count = ctl[2];
    uint start = ctl[1];
    if (q0 >= count) {
        return;
    }
    uint last = start + min(q0 + QT, count) - 1;
    uint from = split * CHUNK;
    if (from > last) {
        return;
    }
    uint to = min(from + CHUNK, last + 1);

    threadgroup half4 kt[KT * D / 4];
    threadgroup half4 vt[KT * D / 4];
    threadgroup float st[4][8 * KT];
    threadgroup float dg[4][64];

    uint j = (sg * 8) / QT;
    uint tl0 = (sg * 8) % QT;
    uint head = kvh * N_REP + j;

    simdgroup_matrix<float, 8, 8> q[DT];
    simdgroup_matrix<float, 8, 8> o[DT];
    const device float *qp = a + p.q_off + (q0 + tl0) * p.q_stride + head * Q_HEAD;
    for (uint k = 0; k < DT; k++) {
        simdgroup_load(q[k], qp + k * 8, p.q_stride);
        o[k] = simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint r = lane / 4;
    uint c0 = (lane % 4) * (KT / 4);
    uint qpos = start + q0 + tl0 + r;
    float m = -1e30f;
    float l = 0.0f;
    for (uint e = lane; e < 64; e += 32) {
        dg[sg][e] = 0.0f;
    }

    for (uint i0 = from; i0 < to; i0 += KT) {
        uint n = min(KT, to - i0);
        uint row0 = kvh * p.ctx + i0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        load_tile(kt, kv, kv8, K_Q8, p.kc_off, p.ks_off, row0, n, t);
        load_tile(vt, kv, kv8, V_Q8, p.vc_off, p.vs_off, row0, n, t);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const threadgroup half *kh = (const threadgroup half *)kt;
        const threadgroup half *vh = (const threadgroup half *)vt;
        for (uint cb = 0; cb < KT / 8; cb++) {
            simdgroup_matrix<float, 8, 8> s(0.0f);
            for (uint k = 0; k < DT; k++) {
                simdgroup_matrix<half, 8, 8> kb;
                simdgroup_load(kb, kh + cb * 8 * D + k * 8, D, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s, q[k], kb, s);
            }
            simdgroup_store(s, st[sg] + cb * 8, KT);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        float x[KT / 4];
        bool ok[KT / 4];
        float mx = -1e30f;
        for (uint e = 0; e < KT / 4; e++) {
            ok[e] = i0 + c0 + e <= qpos && c0 + e < n;
            x[e] = st[sg][r * KT + c0 + e] * p.scale;
            mx = ok[e] ? max(mx, x[e]) : mx;
        }
        mx = max(mx, simd_shuffle_xor(mx, 1));
        mx = max(mx, simd_shuffle_xor(mx, 2));
        float mn = max(m, mx);
        float sum = 0.0f;
        for (uint e = 0; e < KT / 4; e++) {
            float pe = ok[e] ? exp(x[e] - mn) : 0.0f;
            st[sg][r * KT + c0 + e] = pe;
            sum += pe;
        }
        sum += simd_shuffle_xor(sum, 1);
        sum += simd_shuffle_xor(sum, 2);
        float cf = exp(m - mn);
        l = l * cf + sum;
        m = mn;
        if (lane % 4 == 0) {
            dg[sg][r * 9] = cf;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_matrix<float, 8, 8> sc;
        simdgroup_load(sc, dg[sg], 8);
        simdgroup_matrix<float, 8, 8> pm[KT / 8];
        for (uint cb = 0; cb < KT / 8; cb++) {
            simdgroup_load(pm[cb], st[sg] + cb * 8, KT);
        }
        for (uint k = 0; k < DT; k++) {
            simdgroup_multiply(o[k], sc, o[k]);
            for (uint cb = 0; cb < KT / 8; cb++) {
                simdgroup_matrix<half, 8, 8> vb;
                simdgroup_load(vb, vh + cb * 8 * D + k * 8, D);
                simdgroup_multiply_accumulate(o[k], pm[cb], vb, o[k]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float *base = a + p.part_off + (q0 + tl0) * p.part_stride + (head * p.n_split + split) * PART;
    for (uint k = 0; k < DT; k++) {
        simdgroup_store(o[k], base + 2 + k * 8, p.part_stride);
    }
    if (lane % 4 == 0) {
        base[r * p.part_stride] = m;
        base[r * p.part_stride + 1] = l;
    }
}
