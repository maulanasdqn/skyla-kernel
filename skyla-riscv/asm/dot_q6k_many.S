# void skyla_rv_dot_q6k_many(const uint8_t *block, const int8_t *xq, size_t stride,
#                            size_t tokens, const float *ws, const float *xd,
#                            float *out)
#
# One Q6_K super-block times `tokens` int8 vectors. Vector t starts at
# xq + t * stride and its block scales at xd + t * stride / 32. ws[s] is
# d * sc[s] of the values 16 s to 16 s + 15. The layout is the one of
# skyla_rv_dot_q6k. Each group decodes its four parts once into v16 to v19,
# then adds their products with each vector to out[t], in the same order as
# skyla_rv_dot_q6k.

    .option push
    .option arch, +v
    .text
    .globl skyla_rv_dot_q6k_many
    .p2align 2
    .type skyla_rv_dot_q6k_many, @function

# Decode the four parts of the group at byte offsets \ql and \qh of the block
# into v16 to v19 as int8 values from -32 to 31.
.macro q6km_decode ql, qh
    addi t1, a0, \ql
    vle8.v v2, (t1)
    addi t1, a0, \ql + 32
    vle8.v v3, (t1)
    addi t1, a0, \qh
    vle8.v v12, (t1)

    vand.vi v16, v2, 15
    vand.vi v5, v12, 3
    vsll.vi v5, v5, 4
    vor.vv v16, v16, v5
    vsub.vx v16, v16, a7

    vand.vi v17, v3, 15
    vsrl.vi v5, v12, 2
    vand.vi v5, v5, 3
    vsll.vi v5, v5, 4
    vor.vv v17, v17, v5
    vsub.vx v17, v17, a7

    vsrl.vi v18, v2, 4
    vsrl.vi v5, v12, 4
    vand.vi v5, v5, 3
    vsll.vi v5, v5, 4
    vor.vv v18, v18, v5
    vsub.vx v18, v18, a7

    vsrl.vi v19, v3, 4
    vsrl.vi v5, v12, 6
    vsll.vi v5, v5, 4
    vor.vv v19, v19, v5
    vsub.vx v19, v19, a7
.endm

# Add the product of part \q with the values at t2 + \x to fa0. The scale is
# ws at \sc times the block scale at t3 + \xd.
.macro q6km_part q, x, sc, xd
    addi t1, t2, \x
    vle8.v v6, (t1)
    vwmul.vv v8, \q, v6
    vsetvli zero, t0, e16, m2, ta, ma
    vwredsum.vs v10, v8, v1
    vsetvli zero, t0, e32, m1, ta, ma
    vmv.x.s t1, v10
    fcvt.s.w ft0, t1
    flw ft1, \sc(a4)
    flw ft2, \xd(t3)
    fmul.s ft1, ft1, ft2
    fmadd.s fa0, ft0, ft1, fa0
    vsetvli zero, t0, e8, m1, ta, ma
.endm

# One group: decode it, then loop over the vectors. The group values start
# at byte \x of each vector, its first scale is at byte \sc of ws, and its
# block scales start at byte \xd of each vector's scales.
.macro q6km_group ql, qh, x, sc, xd
    q6km_decode \ql, \qh
    mv t2, a1
    mv t3, a5
    mv t4, a6
    mv t5, a3
1:
    flw fa0, 0(t4)
    q6km_part v16, \x, \sc, \xd
    q6km_part v17, \x + 32, \sc + 8, \xd + 4
    q6km_part v18, \x + 64, \sc + 16, \xd + 8
    q6km_part v19, \x + 96, \sc + 24, \xd + 12
    fsw fa0, 0(t4)
    add t2, t2, a2
    add t3, t3, t6
    addi t4, t4, 4
    addi t5, t5, -1
    bnez t5, 1b
.endm

skyla_rv_dot_q6k_many:
    li t0, 16
    li a7, 32
    srli t6, a2, 3
    vsetvli zero, t0, e32, m1, ta, ma
    vmv.s.x v1, zero
    vsetvli zero, t0, e8, m1, ta, ma
    q6km_group 0, 128, 0, 0, 0
    q6km_group 16, 144, 16, 4, 0
    q6km_group 64, 160, 128, 32, 16
    q6km_group 80, 176, 144, 36, 16
    ret
    .size skyla_rv_dot_q6k_many, . - skyla_rv_dot_q6k_many
    .purgem q6km_decode
    .purgem q6km_part
    .purgem q6km_group
    .option pop
