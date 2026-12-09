// float skyla_a64_dot_f32(const float *a, const float *b, size_t n)
//
// The dot product of two f32 vectors of any length, with four 4-lane sums.
// AAPCS64: a in x0, b in x1, n in x2, the result in s0. The kernels use
// only v0 to v7 and v16 to v31, because v8 to v15 are callee-saved.

    .text
    .globl skyla_a64_dot_f32
    .p2align 4
skyla_a64_dot_f32:
    movi v0.4s, #0
    movi v1.4s, #0
    movi v2.4s, #0
    movi v3.4s, #0
1:
    cmp x2, #16
    b.lo 2f
    ld1 {v4.4s, v5.4s, v6.4s, v7.4s}, [x0], #64
    ld1 {v16.4s, v17.4s, v18.4s, v19.4s}, [x1], #64
    fmla v0.4s, v4.4s, v16.4s
    fmla v1.4s, v5.4s, v17.4s
    fmla v2.4s, v6.4s, v18.4s
    fmla v3.4s, v7.4s, v19.4s
    sub x2, x2, #16
    b 1b
2:
    cmp x2, #4
    b.lo 3f
    ld1 {v4.4s}, [x0], #16
    ld1 {v16.4s}, [x1], #16
    fmla v0.4s, v4.4s, v16.4s
    sub x2, x2, #4
    b 2b
3:
    fadd v0.4s, v0.4s, v1.4s
    fadd v2.4s, v2.4s, v3.4s
    fadd v0.4s, v0.4s, v2.4s
    faddp v0.4s, v0.4s, v0.4s
    faddp s0, v0.2s
4:
    cbz x2, 5f
    ldr s4, [x0], #4
    ldr s16, [x1], #4
    fmadd s0, s4, s16, s0
    sub x2, x2, #1
    b 4b
5:
    ret
