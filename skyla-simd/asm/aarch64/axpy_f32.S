// void skyla_a64_axpy_f32(float *y, float a, const float *x, size_t n)
//
// y += a * x for f32 vectors of any length.
// AAPCS64: y in x0, a in s0, x in x1, n in x2.

    .text
    .globl skyla_a64_axpy_f32
    .p2align 4
skyla_a64_axpy_f32:
    dup v31.4s, v0.s[0]
1:
    cmp x2, #4
    b.lo 2f
    ld1 {v1.4s}, [x0]
    ld1 {v2.4s}, [x1], #16
    fmla v1.4s, v2.4s, v31.4s
    st1 {v1.4s}, [x0], #16
    sub x2, x2, #4
    b 1b
2:
    cbz x2, 3f
    ldr s1, [x0]
    ldr s2, [x1], #4
    fmadd s1, s2, s0, s1
    str s1, [x0], #4
    sub x2, x2, #1
    b 2b
3:
    ret
