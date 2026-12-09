// float skyla_a64_dot_q8_0(const uint8_t *row, const int8_t *xq,
//                          const float *xd, size_t blocks)
//
// The dot product of a Q8_0 row with an int8 vector. A row block is an f16
// scale and 32 int8 values (34 bytes); xd[b] is the scale of vector block b.
// The kernel converts each f16 scale itself, so the caller makes one call
// for a row. Two sdot instructions give each block four int32 sums, which
// add to a 4-lane float accumulator times the two scales. Even and odd blocks
// use two accumulators, so that in-order cores do not wait on one chain.
// AAPCS64: row in x0, xq in x1, xd in x2, blocks in x3, the result in s0.

    .arch armv8.2-a+dotprod
    .text
    .globl skyla_a64_dot_q8_0
    .p2align 4
skyla_a64_dot_q8_0:
    movi v0.4s, #0
    movi v1.4s, #0
1:
    cmp x3, #2
    b.lo 2f
    ldr h16, [x0]
    ldr h17, [x0, #34]
    add x5, x0, #2
    ld1 {v2.16b, v3.16b}, [x5]
    add x5, x0, #36
    ld1 {v4.16b, v5.16b}, [x5]
    ld1 {v18.16b, v19.16b, v20.16b, v21.16b}, [x1], #64
    ldp s22, s23, [x2], #8
    fcvt s16, h16
    fcvt s17, h17
    fmul s16, s16, s22
    fmul s17, s17, s23
    movi v6.4s, #0
    movi v7.4s, #0
    sdot v6.4s, v2.16b, v18.16b
    sdot v7.4s, v4.16b, v20.16b
    sdot v6.4s, v3.16b, v19.16b
    sdot v7.4s, v5.16b, v21.16b
    scvtf v6.4s, v6.4s
    scvtf v7.4s, v7.4s
    fmla v0.4s, v6.4s, v16.s[0]
    fmla v1.4s, v7.4s, v17.s[0]
    add x0, x0, #68
    sub x3, x3, #2
    b 1b
2:
    cbz x3, 3f
    ldr h16, [x0]
    add x5, x0, #2
    ld1 {v2.16b, v3.16b}, [x5]
    ld1 {v18.16b, v19.16b}, [x1]
    ldr s22, [x2]
    fcvt s16, h16
    fmul s16, s16, s22
    movi v6.4s, #0
    sdot v6.4s, v2.16b, v18.16b
    sdot v6.4s, v3.16b, v19.16b
    scvtf v6.4s, v6.4s
    fmla v0.4s, v6.4s, v16.s[0]
3:
    fadd v0.4s, v0.4s, v1.4s
    faddp v0.4s, v0.4s, v0.4s
    faddp s0, v0.2s
    ret
