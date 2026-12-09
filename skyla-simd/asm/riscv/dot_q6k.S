# float skyla_rv_dot_q6k(const uint8_t *block, const int8_t *xq, const float *scales)
#
# The dot product of one Q6_K super-block (210 bytes, 256 values) with an
# int8 vector. scales[s] is d * sc[s] times the vector scale of the values
# 16 s to 16 s + 15.
# Each half of the block has 64 bytes of low bits (ql) and 32 bytes of high
# bits (qh). For l in 0..32 of a half, ql[l], ql[l + 32] and qh[l] give the
# values l, l + 32, l + 64 and l + 96. A value is q - 32, from -32 to 31.
# One group takes 16 lanes of l, so each of its four parts has one scale.

    .option push
    .option arch, +v
    .text
    .globl skyla_rv_dot_q6k
    .p2align 2
    .type skyla_rv_dot_q6k, @function

# Multiply the int8 values in v4 by xq at a1 + \x, sum them, and add the sum
# times the scale at a2 + \sc to fa0.
.macro q6k_acc x, sc
    addi t1, a1, \x
    vle8.v v6, (t1)
    vwmul.vv v8, v4, v6
    vsetvli zero, t0, e16, m2, ta, ma
    vwredsum.vs v10, v8, v1
    vsetvli zero, t0, e32, m1, ta, ma
    vmv.x.s t2, v10
    fcvt.s.w ft0, t2
    flw ft1, \sc(a2)
    fmadd.s fa0, ft0, ft1, fa0
    vsetvli zero, t0, e8, m1, ta, ma
.endm

# One group: 16 lanes of l, at byte offsets \ql and \qh of the block, with
# its values at byte offset \x of xq and its first scale at \sc.
.macro q6k_group ql, qh, x, sc
    addi t1, a0, \ql
    vle8.v v2, (t1)
    addi t1, a0, \ql + 32
    vle8.v v3, (t1)
    addi t1, a0, \qh
    vle8.v v12, (t1)

    vand.vi v4, v2, 15
    vand.vi v5, v12, 3
    vsll.vi v5, v5, 4
    vor.vv v4, v4, v5
    vsub.vx v4, v4, t6
    q6k_acc \x, \sc

    vand.vi v4, v3, 15
    vsrl.vi v5, v12, 2
    vand.vi v5, v5, 3
    vsll.vi v5, v5, 4
    vor.vv v4, v4, v5
    vsub.vx v4, v4, t6
    q6k_acc \x + 32, \sc + 8

    vsrl.vi v4, v2, 4
    vsrl.vi v5, v12, 4
    vand.vi v5, v5, 3
    vsll.vi v5, v5, 4
    vor.vv v4, v4, v5
    vsub.vx v4, v4, t6
    q6k_acc \x + 64, \sc + 16

    vsrl.vi v4, v3, 4
    vsrl.vi v5, v12, 6
    vsll.vi v5, v5, 4
    vor.vv v4, v4, v5
    vsub.vx v4, v4, t6
    q6k_acc \x + 96, \sc + 24
.endm

skyla_rv_dot_q6k:
    li t0, 16
    li t6, 32
    fmv.w.x fa0, zero
    vsetvli zero, t0, e32, m1, ta, ma
    vmv.s.x v1, zero
    vsetvli zero, t0, e8, m1, ta, ma
    q6k_group 0, 128, 0, 0
    q6k_group 16, 144, 16, 4
    q6k_group 64, 160, 128, 32
    q6k_group 80, 176, 144, 36
    ret
    .size skyla_rv_dot_q6k, . - skyla_rv_dot_q6k
    .purgem q6k_acc
    .purgem q6k_group
    .option pop
