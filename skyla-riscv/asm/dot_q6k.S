# float skyla_rv_dot_q6k(const uint8_t *block, const float *x, const float *scales)
#
# The dot product of one Q6_K super-block (210 bytes, 256 values) with x.
# scales[i] is d * sc[i] for the 16 sub-blocks of 16 values.
# Each half of the block has 64 bytes of low bits (ql) and 32 bytes of high
# bits (qh). For l in 0..32 of a half, ql[l], ql[l + 32] and qh[l] give the
# four values l, l + 32, l + 64 and l + 96. A value is scale * (q - 32).
# One group takes 16 lanes of l, so all four values share one scale each.

    .option push
    .option arch, +v
    .text
    .globl skyla_rv_dot_q6k
    .p2align 2
    .type skyla_rv_dot_q6k, @function

# Widen the signed values in v4, multiply them by x at a1 + \x and add the
# products, times the scale at a2 + \sc, to v8.
.macro q6k_acc x, sc
    vsetvli zero, t0, e32, m4, ta, ma
    vsext.vf4 v12, v4
    vfcvt.f.x.v v12, v12
    addi t1, a1, \x
    vle32.v v16, (t1)
    flw ft0, \sc(a2)
    vfmul.vv v12, v12, v16
    vfmacc.vf v8, ft0, v12
    vsetvli zero, t0, e8, m1, ta, ma
.endm

# One group: 16 lanes of l, at byte offsets \ql and \qh of the block, with
# x and the scales at byte offsets \x and \sc.
.macro q6k_group ql, qh, x, sc
    vsetvli zero, t0, e8, m1, ta, ma
    addi t1, a0, \ql
    vle8.v v1, (t1)
    addi t1, a0, \ql + 32
    vle8.v v2, (t1)
    addi t1, a0, \qh
    vle8.v v3, (t1)

    vand.vi v4, v1, 15
    vand.vi v5, v3, 3
    vsll.vi v5, v5, 4
    vor.vv v4, v4, v5
    vsub.vx v4, v4, t6
    q6k_acc \x, \sc

    vand.vi v4, v2, 15
    vsrl.vi v5, v3, 2
    vand.vi v5, v5, 3
    vsll.vi v5, v5, 4
    vor.vv v4, v4, v5
    vsub.vx v4, v4, t6
    q6k_acc \x + 128, \sc + 8

    vsrl.vi v4, v1, 4
    vsrl.vi v5, v3, 4
    vand.vi v5, v5, 3
    vsll.vi v5, v5, 4
    vor.vv v4, v4, v5
    vsub.vx v4, v4, t6
    q6k_acc \x + 256, \sc + 16

    vsrl.vi v4, v2, 4
    vsrl.vi v5, v3, 6
    vsll.vi v5, v5, 4
    vor.vv v4, v4, v5
    vsub.vx v4, v4, t6
    q6k_acc \x + 384, \sc + 24
.endm

skyla_rv_dot_q6k:
    li t0, 16
    li t6, 32
    vsetvli zero, t0, e32, m4, ta, ma
    vmv.v.i v8, 0
    q6k_group 0, 128, 0, 0
    q6k_group 16, 144, 64, 4
    q6k_group 64, 160, 512, 32
    q6k_group 80, 176, 576, 36

    vsetvli zero, t0, e32, m4, ta, ma
    fmv.w.x ft1, zero
    vfmv.s.f v16, ft1
    vfredusum.vs v16, v8, v16
    vfmv.f.s fa0, v16
    ret
    .size skyla_rv_dot_q6k, . - skyla_rv_dot_q6k
    .option pop
