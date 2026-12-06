#include <metal_stdlib>
using namespace metal;

#ifndef LANES
#define LANES 32
#endif

#ifndef SPEC_0
#define SPEC_0 2
#endif
#ifndef SPEC_1
#define SPEC_1 64
#endif
#ifndef SPEC_2
#define SPEC_2 0
#endif
#ifndef SPEC_3
#define SPEC_3 0
#endif
#ifndef SPEC_4
#define SPEC_4 128
#endif
#ifndef SPEC_5
#define SPEC_5 128
#endif
constant uint N_REP = SPEC_0;
constant uint CHUNK = SPEC_1;
constant bool K_Q8 = (SPEC_2) != 0;
constant bool V_Q8 = (SPEC_3) != 0;
constant uint HEAD_DIM = SPEC_4;
constant uint Q_HEAD = SPEC_5;

// Each lane takes EL consecutive dims of every key and value, as NV vectors.
constant uint EL = HEAD_DIM / LANES;
constant uint NV = EL / 4;
constant uint PART = HEAD_DIM + 2;
// Query heads that one simdgroup takes. With eight heads per KV head, two
// simdgroups read the same keys, but four heads keep the work per key low
// enough to hide the loads. The engine dispatches N_REP / HP of them.
constant uint HP = N_REP < 4 ? N_REP : 4;
// Keys loaded before use. Two keep the q and acc arrays in registers.
constant uint UNROLL = 2;

// A zero chunk sizes the key splits at run time (decode): the positions are
// spread over all n_split splits, which the engine sets to fill the GPU.
// attention_merge uses the same rule.
constant uint MIN_CHUNK = 8;

static inline uint split_chunk(uint chunk, uint n_pos, uint n_split) {
    return chunk != 0 ? chunk : max(MIN_CHUNK, (n_pos + n_split - 1) / n_split);
}

struct Push {
    uint q_off;
    uint part_off;
    uint kc_off;
    uint vc_off;
    uint n_kv;
    uint n_split;
    float scale;
    uint q_stride;
    uint part_stride;
    uint ks_off;
    uint vs_off;
    uint ctx;
};

static inline void load(
    thread float4 *v,
    const device half *kv,
    const device char *kv8,
    const device half *kvs,
    constant Push &p,
    bool q8, uint cache, uint scales, uint i, uint kvh, uint lane)
{
    uint row = kvh * p.ctx + i;
    uint at = row * HEAD_DIM + lane * EL;
    if (!q8) {
        for (uint n = 0; n < NV; n++) {
            v[n] = float4(*(const device half4 *)(kv + cache + at + 4 * n));
        }
        return;
    }
    float s = float(kvs[scales + row * (HEAD_DIM / 32) + lane * EL / 32]);
    for (uint n = 0; n < NV; n++) {
        v[n] = float4(*(const device char4 *)(kv8 + cache + at + 4 * n)) * s;
    }
}

// A shuffle butterfly; simd_sum is slower here on Apple GPUs.
static inline float lane_sum(float v) {
    for (ushort d = 1; d < LANES; d *= 2) {
        v += simd_shuffle_xor(v, d);
    }
    return v;
}

kernel void attention(
    device float *a            [[buffer(0)]],
    const device uint *ctl     [[buffer(1)]],
    const device half *kv      [[buffer(2)]],
    const device char *kv8     [[buffer(3)]],
    const device half *kvs     [[buffer(4)]],
    constant Push &p           [[buffer(5)]],
    uint3 wg   [[threadgroup_position_in_grid]],
    uint3 lid  [[thread_position_in_threadgroup]])
{
    uint kvh = wg.x / (N_REP / HP);
    uint h0 = wg.x * HP;
    uint split = wg.y;
    uint tok = wg.z;
    uint n_pos = ctl[1] + tok + 1;
    uint chunk = split_chunk(CHUNK, n_pos, p.n_split);
    if (tok >= ctl[2] || split * chunk >= n_pos) {
        return;
    }
    uint lane = lid.x;
    uint q_base = p.q_off + tok * p.q_stride;
    uint part_base = p.part_off + tok * p.part_stride;

    float4 q[HP][NV];
    float m[HP];
    float l[HP];
    float4 acc[HP][NV];
    for (uint j = 0; j < HP; j++) {
        uint qb = q_base + (h0 + j) * Q_HEAD + lane * EL;
        for (uint n = 0; n < NV; n++) {
            q[j][n] = float4(a[qb + 4 * n], a[qb + 4 * n + 1], a[qb + 4 * n + 2], a[qb + 4 * n + 3]) * p.scale;
            acc[j][n] = float4(0.0f);
        }
        m[j] = -1e30f;
        l[j] = 0.0f;
    }

    uint end = min(split * chunk + chunk, n_pos);
    for (uint i0 = split * chunk; i0 < end; i0 += UNROLL) {
        float4 k[UNROLL][NV];
        float4 v[UNROLL][NV];
        for (uint u = 0; u < UNROLL; u++) {
            uint i = min(i0 + u, end - 1);
            load(k[u], kv, kv8, kvs, p, K_Q8, p.kc_off, p.ks_off, i, kvh, lane);
            load(v[u], kv, kv8, kvs, p, V_Q8, p.vc_off, p.vs_off, i, kvh, lane);
        }
        for (uint j = 0; j < HP; j++) {
            float s[UNROLL];
            float mn = m[j];
            for (uint u = 0; u < UNROLL; u++) {
                float d = 0.0f;
                for (uint n = 0; n < NV; n++) {
                    d += dot(q[j][n], k[u][n]);
                }
                d = lane_sum(d);
                s[u] = i0 + u < end ? d : -INFINITY;
                mn = max(mn, s[u]);
            }
            float c = exp(m[j] - mn);
            l[j] *= c;
            for (uint n = 0; n < NV; n++) {
                acc[j][n] *= c;
            }
            for (uint u = 0; u < UNROLL; u++) {
                float e = exp(s[u] - mn);
                l[j] += e;
                for (uint n = 0; n < NV; n++) {
                    acc[j][n] += e * v[u][n];
                }
            }
            m[j] = mn;
        }
    }

    for (uint j = 0; j < HP; j++) {
        uint base = part_base + ((h0 + j) * p.n_split + split) * PART;
        if (lane == 0) {
            a[base] = m[j];
            a[base + 1] = l[j];
        }
        for (uint n = 0; n < NV; n++) {
            for (uint e = 0; e < 4; e++) {
                a[base + 2 + lane * EL + 4 * n + e] = acc[j][n][e];
            }
        }
    }
}
