// float skyla_a64_dot_q6k(const uint8_t *block, const int8_t *xq, const float *scales)
//
// The dot product of one Q6_K super-block (210 bytes, 256 values) with an
// int8 vector. scales[s] is d * sc[s] times the vector scale of the values
// 16 s to 16 s + 15. The layout and the group order are the ones of the
// RISC-V kernel: each group takes 16 lanes of l, and its four parts have one
// scale each. NEON has byte shifts, so the bit fields need no masks across
// bytes.
// AAPCS64: block in x0, xq in x1, scales in x2, the result in s0.

    .arch armv8.2-a+dotprod
    .text
    .globl skyla_a64_dot_q6k
    .p2align 4

// Add the product of the bytes in v4 with xq at \x, times the scale at byte
// \sc of scales, to the accumulator v0.
.macro a64q6k_part x, sc
    add x5, x1, #\x
    ld1 {v6.16b}, [x5]
    movi v7.4s, #0
    sdot v7.4s, v4.16b, v6.16b
    scvtf v7.4s, v7.4s
    add x5, x2, #\sc
    ld1r {v16.4s}, [x5]
    fmla v0.4s, v7.4s, v16.4s
.endm

// One group at byte offsets \ql and \qh of the block, with its values at \x
// of xq and its first scale at byte \sc.
.macro a64q6k_group ql, qh, x, sc
    add x5, x0, #\ql
    ld1 {v1.16b}, [x5]
    add x5, x0, #(\ql + 32)
    ld1 {v2.16b}, [x5]
    add x5, x0, #\qh
    ld1 {v3.16b}, [x5]

    and v4.16b, v1.16b, v29.16b
    and v5.16b, v3.16b, v30.16b
    shl v5.16b, v5.16b, #4
    orr v4.16b, v4.16b, v5.16b
    sub v4.16b, v4.16b, v31.16b
    a64q6k_part \x, \sc

    and v4.16b, v2.16b, v29.16b
    ushr v5.16b, v3.16b, #2
    and v5.16b, v5.16b, v30.16b
    shl v5.16b, v5.16b, #4
    orr v4.16b, v4.16b, v5.16b
    sub v4.16b, v4.16b, v31.16b
    a64q6k_part (\x + 32), (\sc + 8)

    ushr v4.16b, v1.16b, #4
    ushr v5.16b, v3.16b, #4
    and v5.16b, v5.16b, v30.16b
    shl v5.16b, v5.16b, #4
    orr v4.16b, v4.16b, v5.16b
    sub v4.16b, v4.16b, v31.16b
    a64q6k_part (\x + 64), (\sc + 16)

    ushr v4.16b, v2.16b, #4
    ushr v5.16b, v3.16b, #6
    shl v5.16b, v5.16b, #4
    orr v4.16b, v4.16b, v5.16b
    sub v4.16b, v4.16b, v31.16b
    a64q6k_part (\x + 96), (\sc + 24)
.endm

skyla_a64_dot_q6k:
    movi v0.4s, #0
    movi v29.16b, #15
    movi v30.16b, #3
    movi v31.16b, #32
    a64q6k_group 0, 128, 0, 0
    a64q6k_group 16, 144, 16, 4
    a64q6k_group 64, 160, 128, 32
    a64q6k_group 80, 176, 144, 36
    faddp v0.4s, v0.4s, v0.4s
    faddp s0, v0.2s
    ret
    .purgem a64q6k_part
    .purgem a64q6k_group
