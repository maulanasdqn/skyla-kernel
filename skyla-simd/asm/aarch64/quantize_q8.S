// void skyla_a64_quantize_q8(const float *x, size_t blocks, int8_t *qs,
//                            float *d, int32_t *sums)
//
// Quantizes x to int8 in blocks of 32. For each block, d is amax / 127 and
// sums is the sum of the int8 values. fcvtns rounds to the nearest even, as
// the other kernel sets do.
// AAPCS64: x in x0, blocks in x1, qs in x2, d in x3, sums in x4.

    .text
    .globl skyla_a64_quantize_q8
    .p2align 4
skyla_a64_quantize_q8:
    cbz x1, 3f
    mov w5, #0x42fe0000
    fmov s30, w5
    fmov s31, #1.0
1:
    ld1 {v0.4s, v1.4s, v2.4s, v3.4s}, [x0], #64
    ld1 {v4.4s, v5.4s, v6.4s, v7.4s}, [x0], #64
    fabs v16.4s, v0.4s
    fabs v17.4s, v1.4s
    fabs v18.4s, v2.4s
    fabs v19.4s, v3.4s
    fabs v20.4s, v4.4s
    fabs v21.4s, v5.4s
    fabs v22.4s, v6.4s
    fabs v23.4s, v7.4s
    fmax v16.4s, v16.4s, v17.4s
    fmax v18.4s, v18.4s, v19.4s
    fmax v20.4s, v20.4s, v21.4s
    fmax v22.4s, v22.4s, v23.4s
    fmax v16.4s, v16.4s, v18.4s
    fmax v20.4s, v20.4s, v22.4s
    fmax v16.4s, v16.4s, v20.4s
    fmaxv s16, v16.4s
    fdiv s17, s16, s30
    str s17, [x3], #4
    movi d18, #0
    fcmp s17, #0.0
    b.eq 2f
    fdiv s18, s31, s17
2:
    fmul v0.4s, v0.4s, v18.s[0]
    fmul v1.4s, v1.4s, v18.s[0]
    fmul v2.4s, v2.4s, v18.s[0]
    fmul v3.4s, v3.4s, v18.s[0]
    fmul v4.4s, v4.4s, v18.s[0]
    fmul v5.4s, v5.4s, v18.s[0]
    fmul v6.4s, v6.4s, v18.s[0]
    fmul v7.4s, v7.4s, v18.s[0]
    fcvtns v0.4s, v0.4s
    fcvtns v1.4s, v1.4s
    fcvtns v2.4s, v2.4s
    fcvtns v3.4s, v3.4s
    fcvtns v4.4s, v4.4s
    fcvtns v5.4s, v5.4s
    fcvtns v6.4s, v6.4s
    fcvtns v7.4s, v7.4s
    add v16.4s, v0.4s, v1.4s
    add v17.4s, v2.4s, v3.4s
    add v18.4s, v4.4s, v5.4s
    add v19.4s, v6.4s, v7.4s
    add v16.4s, v16.4s, v17.4s
    add v18.4s, v18.4s, v19.4s
    add v16.4s, v16.4s, v18.4s
    addv s16, v16.4s
    str s16, [x4], #4
    sqxtn v16.4h, v0.4s
    sqxtn2 v16.8h, v1.4s
    sqxtn v17.4h, v2.4s
    sqxtn2 v17.8h, v3.4s
    sqxtn v18.4h, v4.4s
    sqxtn2 v18.8h, v5.4s
    sqxtn v19.4h, v6.4s
    sqxtn2 v19.8h, v7.4s
    sqxtn v20.8b, v16.8h
    sqxtn2 v20.16b, v17.8h
    sqxtn v21.8b, v18.8h
    sqxtn2 v21.16b, v19.8h
    st1 {v20.16b, v21.16b}, [x2], #32
    subs x1, x1, #1
    b.ne 1b
3:
    ret
