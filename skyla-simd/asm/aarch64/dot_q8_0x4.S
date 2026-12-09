// void skyla_a64_dot_q8_0x4(const uint8_t *group, const int8_t *xq,
//                           const float *xd, size_t blocks, float *out)
//
// Four Q8_0 rows times an int8 vector, in the interleaved Q8_0x4 layout: for
// each block, the four f16 row scales (8 bytes), then 128 bytes in which
// byte group g of each row sits at 16 g + 4 r. One sdot by element then
// multiplies four bytes of all four rows with four bytes of the vector, and
// each lane holds one row, so no horizontal sums are needed. Two int32
// accumulators halve the sdot chain. out[r] is the result of row r.
// AAPCS64: group in x0, xq in x1, xd in x2, blocks in x3, out in x4.

    .arch armv8.2-a+dotprod
    .text
    .globl skyla_a64_dot_q8_0x4
    .p2align 4
skyla_a64_dot_q8_0x4:
    movi v0.4s, #0
    cbz x3, 2f
1:
    ld1 {v16.4h}, [x0], #8
    ld1 {v17.16b, v18.16b, v19.16b, v20.16b}, [x0], #64
    ld1 {v21.16b, v22.16b, v23.16b, v24.16b}, [x0], #64
    ld1 {v25.16b, v26.16b}, [x1], #32
    ldr s6, [x2], #4
    fcvtl v16.4s, v16.4h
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
    fmul v16.4s, v16.4s, v6.s[0]
    fmla v0.4s, v5.4s, v16.4s
    subs x3, x3, #1
    b.ne 1b
2:
    st1 {v0.4s}, [x4]
    ret
