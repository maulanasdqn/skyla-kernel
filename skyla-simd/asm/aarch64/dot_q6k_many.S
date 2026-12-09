// void skyla_a64_dot_q6k_many(const uint8_t *block, const int8_t *xq, size_t stride,
//                             size_t tokens, const float *ws, const float *xd,
//                             float *out)
//
// One Q6_K super-block times `tokens` int8 vectors. Vector t starts at
// xq + t * stride and its block scales at xd + t * stride / 32. ws[s] is
// d * sc[s] of the values 16 s to 16 s + 15. out holds a 4-lane accumulator
// for each vector, 32 bytes apart, and starts at zero. Each group decodes its
// four parts once into v16 to v19, then adds their products with each vector
// to its accumulator, as skyla_a64_dot_q6k does. At the end, the kernel
// leaves the sum of each accumulator in its first lane.
// AAPCS64: block in x0, xq in x1, stride in x2, tokens in x3, ws in x4, xd in
// x5, out in x6.

    .arch armv8.2-a+dotprod
    .text
    .globl skyla_a64_dot_q6k_many
    .p2align 4

// Decode the four parts of the group at \ql and \qh into v16 to v19 as
// signed bytes from -32 to 31.
.macro a64q6km_decode ql, qh
    add x15, x0, #\ql
    ld1 {v1.16b}, [x15]
    add x15, x0, #(\ql + 32)
    ld1 {v2.16b}, [x15]
    add x15, x0, #\qh
    ld1 {v3.16b}, [x15]

    and v16.16b, v1.16b, v29.16b
    and v5.16b, v3.16b, v30.16b
    shl v5.16b, v5.16b, #4
    orr v16.16b, v16.16b, v5.16b
    sub v16.16b, v16.16b, v31.16b

    and v17.16b, v2.16b, v29.16b
    ushr v5.16b, v3.16b, #2
    and v5.16b, v5.16b, v30.16b
    shl v5.16b, v5.16b, #4
    orr v17.16b, v17.16b, v5.16b
    sub v17.16b, v17.16b, v31.16b

    ushr v18.16b, v1.16b, #4
    ushr v5.16b, v3.16b, #4
    and v5.16b, v5.16b, v30.16b
    shl v5.16b, v5.16b, #4
    orr v18.16b, v18.16b, v5.16b
    sub v18.16b, v18.16b, v31.16b

    ushr v19.16b, v2.16b, #4
    ushr v5.16b, v3.16b, #6
    shl v5.16b, v5.16b, #4
    orr v19.16b, v19.16b, v5.16b
    sub v19.16b, v19.16b, v31.16b
.endm

// Add the product of part \q with the values at x11 + \x to the accumulator
// v0. The scale is ws at byte \sc times the block scale at x12 + \xd.
.macro a64q6km_part q, x, sc, xd
    add x15, x11, #\x
    ld1 {v6.16b}, [x15]
    movi v7.4s, #0
    sdot v7.4s, \q\().16b, v6.16b
    scvtf v7.4s, v7.4s
    ldr s20, [x4, #\sc]
    ldr s21, [x12, #\xd]
    fmul s20, s20, s21
    dup v20.4s, v20.s[0]
    fmla v0.4s, v7.4s, v20.4s
.endm

// One group: decode it, then loop over the vectors.
.macro a64q6km_group ql, qh, x, sc, xd
    a64q6km_decode \ql, \qh
    mov x11, x1
    mov x12, x5
    mov x13, x6
    mov x14, x3
1:
    ld1 {v0.4s}, [x13]
    a64q6km_part v16, \x, \sc, \xd
    a64q6km_part v17, (\x + 32), (\sc + 8), (\xd + 4)
    a64q6km_part v18, (\x + 64), (\sc + 16), (\xd + 8)
    a64q6km_part v19, (\x + 96), (\sc + 24), (\xd + 12)
    st1 {v0.4s}, [x13]
    add x13, x13, #32
    add x11, x11, x2
    add x12, x12, x9
    subs x14, x14, #1
    b.ne 1b
.endm

skyla_a64_dot_q6k_many:
    lsr x9, x2, #3
    movi v29.16b, #15
    movi v30.16b, #3
    movi v31.16b, #32
    a64q6km_group 0, 128, 0, 0, 0
    a64q6km_group 16, 144, 16, 4, 0
    a64q6km_group 64, 160, 128, 32, 16
    a64q6km_group 80, 176, 144, 36, 16
    mov x13, x6
    mov x14, x3
2:
    ld1 {v0.4s}, [x13]
    faddp v0.4s, v0.4s, v0.4s
    faddp s0, v0.2s
    str s0, [x13], #32
    subs x14, x14, #1
    b.ne 2b
    ret
    .purgem a64q6km_decode
    .purgem a64q6km_part
    .purgem a64q6km_group
