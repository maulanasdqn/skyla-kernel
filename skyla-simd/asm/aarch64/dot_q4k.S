// float skyla_a64_dot_q4k(const uint8_t *qs, const int8_t *xq, const float *scales)
//
// The dot product of one Q4_K super-block (256 values) with an int8 vector,
// without the block minimums. Each 32 bytes of qs hold two sub-blocks of 32
// values: the low nibbles, then the high nibbles. scales[j] is d * sc[j]
// times the vector scale of sub-block j. The nibbles are 0 to 15, so sdot
// can take them as signed bytes.
// AAPCS64: qs in x0, xq in x1, scales in x2, the result in s0.

    .arch armv8.2-a+dotprod
    .text
    .globl skyla_a64_dot_q4k
    .p2align 4
skyla_a64_dot_q4k:
    movi v0.4s, #0
    movi v31.16b, #15
    mov x5, #4
1:
    ld1 {v1.16b, v2.16b}, [x0], #32
    and v3.16b, v1.16b, v31.16b
    and v4.16b, v2.16b, v31.16b
    ushr v1.16b, v1.16b, #4
    ushr v2.16b, v2.16b, #4
    ld1 {v16.16b, v17.16b, v18.16b, v19.16b}, [x1], #64
    movi v5.4s, #0
    sdot v5.4s, v3.16b, v16.16b
    sdot v5.4s, v4.16b, v17.16b
    scvtf v5.4s, v5.4s
    ld1r {v6.4s}, [x2], #4
    fmla v0.4s, v5.4s, v6.4s
    movi v5.4s, #0
    sdot v5.4s, v1.16b, v18.16b
    sdot v5.4s, v2.16b, v19.16b
    scvtf v5.4s, v5.4s
    ld1r {v6.4s}, [x2], #4
    fmla v0.4s, v5.4s, v6.4s
    subs x5, x5, #1
    b.ne 1b
    faddp v0.4s, v0.4s, v0.4s
    faddp s0, v0.2s
    ret
