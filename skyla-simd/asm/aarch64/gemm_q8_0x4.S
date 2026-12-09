// void skyla_a64_gemm_q8_0x4(const uint8_t *group, const int8_t *xq, size_t stride,
//                            size_t tokens, const float *xd, size_t blocks,
//                            float *out)
//
// Four Q8_0 rows in the Q8_0x4 layout times `tokens` int8 vectors. Vector t
// starts at xq + t * stride and its block scales at xd + t * stride / 32.
// The kernel takes the vectors four at a time: each block of the rows loads
// once into v17 to v24 and serves all four, so the loads and the scale steps
// cost about one instruction for each 1.6 sdot. Each vector gets exactly the
// steps of skyla_a64_dot_q8_0x4, so the results are the same. out[4 t + r]
// is the result of row r and vector t.
// AAPCS64: group in x0, xq in x1, stride in x2, tokens in x3, xd in x4,
// blocks in x5, out in x6.

    .arch armv8.2-a+dotprod
    .text
    .globl skyla_a64_gemm_q8_0x4
    .p2align 4

// The products of the block in v17 to v24 (row scales in v16) with the
// vector block at x\x and its scale at x\s, added to the accumulator v\acc.
.macro a64gemm_token acc, x, s
    ld1 {v25.16b, v26.16b}, [x\x], #32
    ldr s6, [x\s], #4
    movi v5.4s, #0
    movi v7.4s, #0
    sdot v5.4s, v17.16b, v25.4b[0]
    sdot v7.4s, v18.16b, v25.4b[1]
    sdot v5.4s, v19.16b, v25.4b[2]
    sdot v7.4s, v20.16b, v25.4b[3]
    sdot v5.4s, v21.16b, v26.4b[0]
    sdot v7.4s, v22.16b, v26.4b[1]
    sdot v5.4s, v23.16b, v26.4b[2]
    sdot v7.4s, v24.16b, v26.4b[3]
    add v5.4s, v5.4s, v7.4s
    scvtf v5.4s, v5.4s
    fmul v27.4s, v16.4s, v6.s[0]
    fmla v\acc\().4s, v5.4s, v27.4s
.endm

skyla_a64_gemm_q8_0x4:
    lsr x9, x2, #3
1:
    cmp x3, #4
    b.lo 3f
    mov x10, x0
    mov x11, x1
    add x12, x11, x2
    add x13, x12, x2
    add x14, x13, x2
    mov x15, x4
    add x16, x15, x9
    add x17, x16, x9
    add x7, x17, x9
    mov x8, x5
    movi v0.4s, #0
    movi v1.4s, #0
    movi v2.4s, #0
    movi v3.4s, #0
2:
    ld1 {v16.4h}, [x10], #8
    ld1 {v17.16b, v18.16b, v19.16b, v20.16b}, [x10], #64
    ld1 {v21.16b, v22.16b, v23.16b, v24.16b}, [x10], #64
    fcvtl v16.4s, v16.4h
    a64gemm_token 0, 11, 15
    a64gemm_token 1, 12, 16
    a64gemm_token 2, 13, 17
    a64gemm_token 3, 14, 7
    subs x8, x8, #1
    b.ne 2b
    st1 {v0.4s, v1.4s, v2.4s, v3.4s}, [x6], #64
    add x1, x1, x2, lsl #2
    add x4, x4, x9, lsl #2
    sub x3, x3, #4
    b 1b
3:
    cbz x3, 5f
    mov x10, x0
    mov x11, x1
    mov x15, x4
    mov x8, x5
    movi v0.4s, #0
4:
    ld1 {v16.4h}, [x10], #8
    ld1 {v17.16b, v18.16b, v19.16b, v20.16b}, [x10], #64
    ld1 {v21.16b, v22.16b, v23.16b, v24.16b}, [x10], #64
    fcvtl v16.4s, v16.4h
    a64gemm_token 0, 11, 15
    subs x8, x8, #1
    b.ne 4b
    st1 {v0.4s}, [x6], #16
    add x1, x1, x2
    add x4, x4, x9
    sub x3, x3, #1
    b 3b
5:
    ret
    .purgem a64gemm_token
