// void skyla_a64_dot_q4k_many(const uint8_t *qs, const int8_t *xq, size_t stride,
//                             size_t tokens, const float *ws, const float *xd,
//                             float *out)
//
// One Q4_K super-block times `tokens` int8 vectors, without the block
// minimums. Vector t starts at xq + t * stride and its block scales at
// xd + t * stride / 32. ws[j] is d * sc[j] of sub-block j. out holds a
// 4-lane accumulator for each vector, 32 bytes apart, and starts at zero.
// The kernel splits each 32 bytes of qs into nibbles once and adds the
// products with each vector to its accumulator, as skyla_a64_dot_q4k does.
// At the end, it leaves the sum of each accumulator in its first lane.
// AAPCS64: qs in x0, xq in x1, stride in x2, tokens in x3, ws in x4, xd in
// x5, out in x6.

    .arch armv8.2-a+dotprod
    .text
    .globl skyla_a64_dot_q4k_many
    .p2align 4
skyla_a64_dot_q4k_many:
    lsr x9, x2, #3
    movi v31.16b, #15
    mov x10, #4
1:
    ld1 {v1.16b, v2.16b}, [x0], #32
    and v16.16b, v1.16b, v31.16b
    and v17.16b, v2.16b, v31.16b
    ushr v18.16b, v1.16b, #4
    ushr v19.16b, v2.16b, #4
    ldp s20, s21, [x4], #8
    mov x11, x1
    mov x12, x5
    mov x13, x6
    mov x14, x3
2:
    ld1 {v3.16b, v4.16b, v5.16b, v6.16b}, [x11]
    movi v7.4s, #0
    sdot v7.4s, v16.16b, v3.16b
    sdot v7.4s, v17.16b, v4.16b
    scvtf v7.4s, v7.4s
    movi v22.4s, #0
    sdot v22.4s, v18.16b, v5.16b
    sdot v22.4s, v19.16b, v6.16b
    scvtf v22.4s, v22.4s
    ldp s23, s24, [x12]
    fmul s23, s20, s23
    fmul s24, s21, s24
    dup v23.4s, v23.s[0]
    dup v24.4s, v24.s[0]
    ld1 {v25.4s}, [x13]
    fmla v25.4s, v7.4s, v23.4s
    fmla v25.4s, v22.4s, v24.4s
    st1 {v25.4s}, [x13]
    add x13, x13, #32
    add x11, x11, x2
    add x12, x12, x9
    subs x14, x14, #1
    b.ne 2b
    add x1, x1, #64
    add x5, x5, #8
    subs x10, x10, #1
    b.ne 1b
    mov x13, x6
    mov x14, x3
3:
    ld1 {v0.4s}, [x13]
    faddp v0.4s, v0.4s, v0.4s
    faddp s0, v0.2s
    str s0, [x13], #32
    subs x14, x14, #1
    b.ne 3b
    ret
