#include <metal_stdlib>
using namespace metal;

#ifndef LANES
#define LANES 32
#endif

#ifndef SPEC_1
#define SPEC_1 0
#endif
#ifndef SPEC_2
#define SPEC_2 4
#endif
#ifndef SPEC_3
#define SPEC_3 0
#endif
#ifndef SPEC_5
#define SPEC_5 0
#endif
constant bool ACCUM = (SPEC_1) != 0;
constant uint ROWS = SPEC_2;
constant bool MOE = (SPEC_3) != 0;
constant uint INPUT = SPEC_5;

struct Push {
    uint q_off;
    uint d_off;
    uint x_off;
    uint y_off;
    uint n_in;
    uint n_out;
    uint ids_off;
    uint x_stride;
    uint y_stride;
    uint aux_off;
    float eps;
};

// INPUT 1 folds an RMS norm with weights g into x (the caller scales the sums
// by the inverse RMS); INPUT 2 reads silu(x) * up, with up at aux.
static inline float4 load_x(const device float4 *x4, const device float4 *g, uint x_base, uint aux, uint i, thread float &ss) {
    float4 v = x4[x_base + i];
    if (INPUT == 1) {
        ss += dot(v, v);
        v *= g[aux + i];
    } else if (INPUT == 2) {
        v = v / (1.0f + exp(-v)) * x4[aux + i];
    }
    return v;
}

static inline float4 i8x4(uint w) {
    return float4(as_type<int4>(uint4(w << 24, w << 16, w << 8, w)) >> 24);
}

kernel void matvec_q8_0(
    const device uint4 *wq     [[buffer(0)]],
    const device half *wd      [[buffer(1)]],
    const device float4 *x4    [[buffer(2)]],
    device float *y            [[buffer(3)]],
    const device uint *ids     [[buffer(4)]],
    const device float4 *g     [[buffer(5)]],
    constant Push &p           [[buffer(6)]],
    uint3 wg   [[threadgroup_position_in_grid]],
    uint3 lid  [[thread_position_in_threadgroup]],
    uint3 wgs  [[threads_per_threadgroup]])
{
    uint first = (wg.x * wgs.y + lid.y) * ROWS;
    if (first >= p.n_out) {
        return;
    }
    uint slot = wg.y;
    uint base = MOE ? ids[p.ids_off + slot] * p.n_out : 0;
    uint y_off = p.y_off + slot * p.y_stride;
    uint lane = lid.x;
    uint chunks = p.n_in / 16;
    uint blocks = p.n_in / 32;
    uint x_base = (p.x_off + slot * p.x_stride) / 4;

    float acc[ROWS];
    for (uint r = 0; r < ROWS; r++) {
        acc[r] = 0.0f;
    }

    uint aux = p.aux_off / 4;
    float ss = 0.0f;
    for (uint c = lane; c < chunks; c += LANES) {
        float4 x0 = load_x(x4, g, x_base, aux, c * 4, ss);
        float4 x1 = load_x(x4, g, x_base, aux, c * 4 + 1, ss);
        float4 x2 = load_x(x4, g, x_base, aux, c * 4 + 2, ss);
        float4 x3 = load_x(x4, g, x_base, aux, c * 4 + 3, ss);
        for (uint r = 0; r < ROWS; r++) {
            uint row = base + min(first + r, p.n_out - 1);
            uint4 w = wq[p.q_off + row * chunks + c];
            float s = dot(i8x4(w.x), x0) + dot(i8x4(w.y), x1) + dot(i8x4(w.z), x2) + dot(i8x4(w.w), x3);
            acc[r] += float(wd[p.d_off + row * blocks + c / 2]) * s;
        }
    }

    float rms = INPUT == 1 ? rsqrt(simd_sum(ss) / float(p.n_in) + p.eps) : 1.0f;
    for (uint r = 0; r < ROWS; r++) {
        float total = simd_sum(acc[r]) * rms;
        uint row = first + r;
        if (lane == 0 && row < p.n_out) {
            if (ACCUM) {
                y[y_off + row] += total;
            } else {
                y[y_off + row] = total;
            }
        }
    }
}
