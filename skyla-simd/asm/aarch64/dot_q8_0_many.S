// void skyla_a64_dot_q8_0_many(const uint8_t *row, const int8_t *xq, size_t stride,
//                              size_t tokens, const float *unused, const float *xd,
//                              size_t blocks, float *out)
//
// One Q8_0 row times `tokens` int8 vectors. Vector t starts at xq + t * stride
// and its block scales at xd + t * stride / 32. Q8_0 weights need no
// decoding, so the kernel takes the vectors one after the other: the row
// stays in the L1 cache, each vector streams in order, and the sums stay in
// registers. Each vector runs the loop of skyla_a64_dot_q8_0, so the results
// are the same. The sum for vector t goes to out[8 t].
// AAPCS64: row in x0, xq in x1, stride in x2, tokens in x3, xd in x5,
// blocks in x6, out in x7.

    .arch armv8.2-a+dotprod
    .text
    .globl skyla_a64_dot_q8_0_many
    .p2align 4
skyla_a64_dot_q8_0_many:
    lsr x9, x2, #3
1:
    mov x10, x0
    mov x11, x1
    mov x12, x5
    mov x13, x6
    movi v0.4s, #0
    movi v1.4s, #0
2:
    cmp x13, #2
    b.lo 3f
    ldr h16, [x10]
    ldr h17, [x10, #34]
    add x14, x10, #2
    ld1 {v2.16b, v3.16b}, [x14]
    add x14, x10, #36
    ld1 {v4.16b, v5.16b}, [x14]
    ld1 {v18.16b, v19.16b, v20.16b, v21.16b}, [x11], #64
    ldp s22, s23, [x12], #8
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
    add x10, x10, #68
    sub x13, x13, #2
    b 2b
3:
    cbz x13, 4f
    ldr h16, [x10]
    add x14, x10, #2
    ld1 {v2.16b, v3.16b}, [x14]
    ld1 {v18.16b, v19.16b}, [x11]
    ldr s22, [x12]
    fcvt s16, h16
    fmul s16, s16, s22
    movi v6.4s, #0
    sdot v6.4s, v2.16b, v18.16b
    sdot v6.4s, v3.16b, v19.16b
    scvtf v6.4s, v6.4s
    fmla v0.4s, v6.4s, v16.s[0]
4:
    fadd v0.4s, v0.4s, v1.4s
    faddp v0.4s, v0.4s, v0.4s
    faddp s0, v0.2s
    str s0, [x7], #32
    add x1, x1, x2
    add x5, x5, x9
    subs x3, x3, #1
    b.ne 1b
    ret
