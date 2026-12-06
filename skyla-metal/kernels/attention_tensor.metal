#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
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
#define SPEC_4 512
#endif
#ifndef SPEC_5
#define SPEC_5 128
#endif
constant uint N_REP = SPEC_0;
constant bool K_Q8 = (SPEC_1) != 0;
constant bool V_Q8 = (SPEC_2) != 0;
constant bool GATED = (SPEC_3) != 0;
constant uint CHUNK = SPEC_4;

// The tiles fill the 32 KB of threadgroup memory: Q is ROWS x D half and
// the staged values are KT x D half.
constant uint D = SPEC_5;
constant uint ROWS = D == 128 ? 64 : 32;
constant uint QT = ROWS / N_REP;
constant uint KT = D == 128 ? 32 : 16;
constant uint NT = 128;
// Threads that share one row of S, and the columns each of them takes.
constant uint TPR = NT / ROWS;
constant uint COLS = KT / TPR;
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

using TgHalf = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
using TgFloat = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>;
using DevHalf = tensor<device half, dextents<int32_t, 2>, tensor_inline>;

// Stages KT cache rows from row0 as half, with zeros past the n valid ones.
static inline void stage(
    threadgroup half *dst,
    const device half *kv,
    const device char *kv8,
    const device half *kvs,
    bool q8, uint cache, uint scales, uint row0, uint n, uint t)
{
    for (uint e4 = t; e4 < KT * D / 4; e4 += NT) {
        uint r = e4 / (D / 4);
        half4 x = half4(0.0h);
        if (r < n) {
            uint at = row0 * D + e4 * 4;
            if (q8) {
                char4 b = *(const device char4 *)(kv8 + cache + at);
                x = half4(b) * kvs[scales + (row0 + r) * (D / 32) + (e4 * 4 % D) / 32];
            } else {
                x = *(const device half4 *)(kv + cache + at);
            }
        }
        ((threadgroup half4 *)dst)[e4] = x;
    }
}

// Flash attention for a block of prompt tokens on the matrix units. One
// threadgroup takes ROWS query rows (QT tokens of the N_REP heads that share
// one KV head) over one CHUNK of keys. S = Q K^T and O += P V run as
// cooperative tensor ops; the softmax runs on threadgroup memory. The output
// is unnormalized (m, l, acc), and attention_merge combines the chunks.
kernel void attention_tensor(
    device float *a            [[buffer(0)]],
    const device uint *ctl     [[buffer(1)]],
    device half *kv            [[buffer(2)]],
    const device char *kv8     [[buffer(3)]],
    const device half *kvs     [[buffer(4)]],
    constant Push &p           [[buffer(5)]],
    uint3 wg   [[threadgroup_position_in_grid]],
    uint t     [[thread_index_in_threadgroup]])
{
    uint kvh = wg.x;
    uint q0 = wg.y * QT;
    uint split = wg.z;
    uint count = ctl[2];
    uint start = ctl[1];
    if (q0 >= count) {
        return;
    }
    uint n_tok = min(QT, count - q0);
    uint last = start + q0 + n_tok - 1;
    uint from = split * CHUNK;
    if (from > last) {
        return;
    }
    uint to = min(from + CHUNK, last + 1);

    threadgroup half qs[ROWS * D];
    threadgroup half vs[KT * D];
    threadgroup float ss[ROWS * KT];
    // P (half) uses the first half of ss once S is read; the factors use the rest.
    threadgroup float *cfs = ss + ROWS * KT / 2;

    for (uint e4 = t; e4 < ROWS * D / 4; e4 += NT) {
        uint r = e4 / (D / 4);
        uint j = r / QT;
        uint tl = r % QT;
        half4 x = half4(0.0h);
        if (tl < n_tok) {
            uint at = p.q_off + (q0 + tl) * p.q_stride + (kvh * N_REP + j) * Q_HEAD + (e4 % (D / 4)) * 4;
            x = half4(*(const device float4 *)(a + at));
        }
        ((threadgroup half4 *)qs)[e4] = x;
    }

    constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(int(ROWS), int(KT), int(D), false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(int(ROWS), int(D), int(KT), false, false, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<qk_desc, execution_simdgroups<NT / 32>> qk;
    mpp::tensor_ops::matmul2d<pv_desc, execution_simdgroups<NT / 32>> pv;
    TgHalf tq(qs, dextents<int32_t, 2>(D, ROWS), array<int32_t, 2>{1, int(D)});
    TgFloat ts(ss, dextents<int32_t, 2>(KT, ROWS), array<int32_t, 2>{1, int(KT)});
    TgHalf tp((threadgroup half *)ss, dextents<int32_t, 2>(KT, ROWS), array<int32_t, 2>{1, int(KT)});
    TgHalf tv(vs, dextents<int32_t, 2>(D, KT), array<int32_t, 2>{1, int(D)});
    auto o = pv.get_destination_cooperative_tensor<TgHalf, TgHalf, float>();
    #pragma unroll
    for (uint16_t i = 0; i < o.get_capacity(); ++i) {
        if (o.is_valid_element(i)) {
            o[i] = 0.0f;
        }
    }

    uint r = t / TPR;
    uint c0 = (t % TPR) * COLS;
    uint qpos = start + q0 + r % QT;
    float m = -1e30f;
    float l = 0.0f;

    for (uint i0 = from; i0 < to; i0 += KT) {
        uint n = min(KT, to - i0);
        uint row0 = kvh * p.ctx + i0;
        // q8 keys go through vs as half before the values do.
        if (K_Q8) {
            stage(vs, kv, kv8, kvs, true, p.kc_off, p.ks_off, row0, n, t);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            qk.run(tq, tv, ts);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        stage(vs, kv, kv8, kvs, V_Q8, p.vc_off, p.vs_off, row0, n, t);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (!K_Q8) {
            DevHalf tk(kv + p.kc_off + row0 * D, dextents<int32_t, 2>(D, n), array<int32_t, 2>{1, int(D)});
            qk.run(tq, tk, ts);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        float x[COLS];
        bool ok[COLS];
        float mx = -1e30f;
        #pragma unroll
        for (uint e = 0; e < COLS; e++) {
            ok[e] = i0 + c0 + e <= qpos && c0 + e < n;
            x[e] = ss[r * KT + c0 + e] * p.scale;
            mx = ok[e] ? max(mx, x[e]) : mx;
        }
        for (uint s = 1; s < TPR; s *= 2) {
            mx = max(mx, simd_shuffle_xor(mx, s));
        }
        float mn = max(m, mx);
        float sum = 0.0f;
        #pragma unroll
        for (uint e = 0; e < COLS; e++) {
            x[e] = ok[e] ? exp(x[e] - mn) : 0.0f;
            sum += x[e];
        }
        for (uint s = 1; s < TPR; s *= 2) {
            sum += simd_shuffle_xor(sum, s);
        }
        float cf = exp(m - mn);
        l = l * cf + sum;
        m = mn;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup half *ps = (threadgroup half *)ss;
        #pragma unroll
        for (uint e = 0; e < COLS; e++) {
            ps[r * KT + c0 + e] = half(x[e]);
        }
        if (t % TPR == 0) {
            cfs[r] = cf;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint16_t i = 0; i < o.get_capacity(); ++i) {
            if (o.is_valid_element(i)) {
                o[i] *= cfs[o.get_multidimensional_index(i)[1]];
            }
        }
        pv.run(tp, tv, o);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint16_t i = 0; i < o.get_capacity(); ++i) {
        if (o.is_valid_element(i)) {
            auto idx = o.get_multidimensional_index(i);
            uint row = idx[1];
            uint tl = row % QT;
            if (tl < n_tok) {
                uint head = kvh * N_REP + row / QT;
                a[p.part_off + (q0 + tl) * p.part_stride + (head * p.n_split + split) * PART + 2 + idx[0]] = o[i];
            }
        }
    }
    if (t % TPR == 0 && r % QT < n_tok) {
        uint head = kvh * N_REP + r / QT;
        device float *base = a + p.part_off + (q0 + r % QT) * p.part_stride + (head * p.n_split + split) * PART;
        base[0] = m;
        base[1] = l;
    }
}
