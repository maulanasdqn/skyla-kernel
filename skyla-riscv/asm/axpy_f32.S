# void skyla_rv_axpy_f32(float *y, float a, const float *x, size_t n)
#
# y += a * x for f32 vectors of any length.

    .option push
    .option arch, +v
    .text
    .globl skyla_rv_axpy_f32
    .p2align 2
    .type skyla_rv_axpy_f32, @function
skyla_rv_axpy_f32:
1:
    beqz a2, 2f
    vsetvli t0, a2, e32, m8, ta, ma
    vle32.v v8, (a0)
    vle32.v v16, (a1)
    vfmacc.vf v8, fa0, v16
    vse32.v v8, (a0)
    slli t1, t0, 2
    add a0, a0, t1
    add a1, a1, t1
    sub a2, a2, t0
    j 1b
2:
    ret
    .size skyla_rv_axpy_f32, . - skyla_rv_axpy_f32
    .option pop
