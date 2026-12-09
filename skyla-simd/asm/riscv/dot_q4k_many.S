# void skyla_rv_dot_q4k_many(const uint8_t *qs, const int8_t *xq, size_t stride,
#                            size_t tokens, const float *ws, const float *xd,
#                            float *out)
#
# One Q4_K super-block times `tokens` int8 vectors, without the block
# minimums. Vector t starts at xq + t * stride and its block scales at
# xd + t * stride / 32. ws[j] is d * sc[j] of sub-block j. The kernel decodes
# each 32 bytes of qs once and adds the products with each vector to out[t],
# in the same order as skyla_rv_dot_q4k.

    .option push
    .option arch, +v
    .text
    .globl skyla_rv_dot_q4k_many
    .p2align 2
    .type skyla_rv_dot_q4k_many, @function
skyla_rv_dot_q4k_many:
    li t0, 32
    li a7, 4
    srli t6, a2, 3
    vsetvli zero, t0, e32, m1, ta, ma
    vmv.s.x v1, zero
1:
    vsetvli zero, t0, e8, m2, ta, ma
    vle8.v v2, (a0)
    vand.vi v4, v2, 15
    vsrl.vi v6, v2, 4
    flw ft4, 0(a4)
    flw ft5, 4(a4)
    mv t2, a1
    mv t3, a5
    mv t4, a6
    mv t5, a3
2:
    vsetvli zero, t0, e8, m2, ta, ma
    vle8.v v12, (t2)
    addi t1, t2, 32
    vle8.v v14, (t1)
    vwmul.vv v16, v4, v12
    vwmul.vv v20, v6, v14
    vsetvli zero, t0, e16, m4, ta, ma
    vwredsum.vs v8, v16, v1
    vwredsum.vs v9, v20, v1
    vsetvli zero, t0, e32, m1, ta, ma
    vmv.x.s t1, v8
    fcvt.s.w ft0, t1
    vmv.x.s t1, v9
    fcvt.s.w ft1, t1
    flw ft2, 0(t3)
    flw ft3, 4(t3)
    fmul.s ft2, ft4, ft2
    fmul.s ft3, ft5, ft3
    flw fa0, 0(t4)
    fmadd.s fa0, ft0, ft2, fa0
    fmadd.s fa0, ft1, ft3, fa0
    fsw fa0, 0(t4)
    add t2, t2, a2
    add t3, t3, t6
    addi t4, t4, 4
    addi t5, t5, -1
    bnez t5, 2b
    addi a0, a0, 32
    addi a1, a1, 64
    addi a4, a4, 8
    addi a5, a5, 8
    addi a7, a7, -1
    bnez a7, 1b
    ret
    .size skyla_rv_dot_q4k_many, . - skyla_rv_dot_q4k_many
    .option pop
