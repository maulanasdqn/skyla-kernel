# void skyla_rv_dot_q8_0_many(const uint8_t *row, const int8_t *xq, size_t stride,
#                             size_t tokens, const float *wd, const float *xd,
#                             size_t blocks, float *out)
#
# One Q8_0 row times `tokens` int8 vectors. Vector t starts at xq + t * stride
# and its block scales at xd + t * stride / 32. wd[b] is the f32 scale of row
# block b. The kernel loads each row block once and adds its product with
# each vector to out[t], in the same order as skyla_rv_dot_q8_0.

    .option push
    .option arch, +v
    .text
    .globl skyla_rv_dot_q8_0_many
    .p2align 2
    .type skyla_rv_dot_q8_0_many, @function
skyla_rv_dot_q8_0_many:
    li t0, 32
    srli t6, a2, 3
    vsetvli zero, t0, e32, m1, ta, ma
    vmv.s.x v1, zero
1:
    beqz a6, 3f
    addi t1, a0, 2
    vsetvli zero, t0, e8, m2, ta, ma
    vle8.v v2, (t1)
    flw ft2, 0(a4)
    mv t2, a1
    mv t3, a5
    mv t4, a7
    mv t5, a3
2:
    vsetvli zero, t0, e8, m2, ta, ma
    vle8.v v4, (t2)
    vwmul.vv v8, v2, v4
    vsetvli zero, t0, e16, m4, ta, ma
    vwredsum.vs v12, v8, v1
    vsetvli zero, t0, e32, m1, ta, ma
    vmv.x.s t1, v12
    fcvt.s.w ft0, t1
    flw ft1, 0(t3)
    fmul.s ft1, ft2, ft1
    flw ft3, 0(t4)
    fmadd.s ft3, ft0, ft1, ft3
    fsw ft3, 0(t4)
    add t2, t2, a2
    add t3, t3, t6
    addi t4, t4, 4
    addi t5, t5, -1
    bnez t5, 2b
    addi a0, a0, 34
    addi a1, a1, 32
    addi a4, a4, 4
    addi a5, a5, 4
    addi a6, a6, -1
    j 1b
3:
    ret
    .size skyla_rv_dot_q8_0_many, . - skyla_rv_dot_q8_0_many
    .option pop
