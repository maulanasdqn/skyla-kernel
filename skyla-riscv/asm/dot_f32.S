# float skyla_rv_dot_f32(const float *a, const float *b, size_t n)
#
# The dot product of two f32 vectors of any length. Each lane keeps its own
# sum. The loop is tail-undisturbed, so a short last pass keeps the sums of
# the lanes past its length.

    .option push
    .option arch, +v
    .text
    .globl skyla_rv_dot_f32
    .p2align 2
    .type skyla_rv_dot_f32, @function
skyla_rv_dot_f32:
    vsetvli t0, zero, e32, m8, ta, ma
    vmv.v.i v8, 0
1:
    beqz a2, 2f
    vsetvli t0, a2, e32, m8, tu, ma
    vle32.v v16, (a0)
    vle32.v v24, (a1)
    vfmacc.vv v8, v16, v24
    slli t1, t0, 2
    add a0, a0, t1
    add a1, a1, t1
    sub a2, a2, t0
    j 1b
2:
    vsetvli t0, zero, e32, m8, ta, ma
    fmv.w.x ft0, zero
    vfmv.s.f v16, ft0
    vfredusum.vs v16, v8, v16
    vfmv.f.s fa0, v16
    ret
    .size skyla_rv_dot_f32, . - skyla_rv_dot_f32
    .option pop
