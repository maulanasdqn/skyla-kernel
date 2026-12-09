# float skyla_rv_dot_q4k(const uint8_t *qs, const float *x,
#                        const float *scales, const float *mins)
#
# The dot product of one Q4_K super-block (256 values) with x. qs is the 128
# bytes of 4-bit values. scales[j] is d * sc[j] and mins[j] is dmin * m[j] for
# the 8 sub-blocks of 32 values. Each 32 bytes of qs hold two sub-blocks: the
# low nibbles, then the high nibbles. A value is scales[j] * q - mins[j].

    .option push
    .option arch, +v
    .text
    .globl skyla_rv_dot_q4k
    .p2align 2
    .type skyla_rv_dot_q4k, @function
skyla_rv_dot_q4k:
    li t0, 32
    li t1, 4
    vsetvli zero, t0, e32, m8, ta, ma
    vmv.v.i v8, 0
1:
    vsetvli zero, t0, e8, m2, ta, ma
    vle8.v v0, (a0)
    vand.vi v2, v0, 15
    vsrl.vi v4, v0, 4
    vsetvli zero, t0, e32, m8, ta, ma

    vzext.vf4 v24, v2
    vfcvt.f.xu.v v24, v24
    vle32.v v16, (a1)
    flw ft0, 0(a2)
    flw ft1, 0(a3)
    vfmul.vv v24, v24, v16
    vfmacc.vf v8, ft0, v24
    vfnmsac.vf v8, ft1, v16
    addi a1, a1, 128

    vzext.vf4 v24, v4
    vfcvt.f.xu.v v24, v24
    vle32.v v16, (a1)
    flw ft0, 4(a2)
    flw ft1, 4(a3)
    vfmul.vv v24, v24, v16
    vfmacc.vf v8, ft0, v24
    vfnmsac.vf v8, ft1, v16
    addi a1, a1, 128

    addi a0, a0, 32
    addi a2, a2, 8
    addi a3, a3, 8
    addi t1, t1, -1
    bnez t1, 1b

    fmv.w.x ft1, zero
    vfmv.s.f v16, ft1
    vfredusum.vs v16, v8, v16
    vfmv.f.s fa0, v16
    ret
    .size skyla_rv_dot_q4k, . - skyla_rv_dot_q4k
    .option pop
