# void skyla_rv_quantize_q8(const float *x, size_t blocks, int8_t *qs,
#                           float *d, int32_t *sums)
#
# Quantizes x to int8 in blocks of 32. For each block, d is amax / 127 and
# sums is the sum of the int8 values. The matvec kernels use the sums for
# the block minimums of Q4_K. The conversion rounds to the nearest even.

    .option push
    .option arch, +v
    .text
    .globl skyla_rv_quantize_q8
    .p2align 2
    .type skyla_rv_quantize_q8, @function
skyla_rv_quantize_q8:
    beqz a1, 3f
    li t0, 32
    fmv.w.x ft3, zero
    li t1, 0x42fe0000
    fmv.w.x ft4, t1
    li t1, 0x3f800000
    fmv.w.x ft5, t1
1:
    vsetvli zero, t0, e32, m8, ta, ma
    vle32.v v8, (a0)
    vfabs.v v16, v8
    vfmv.s.f v0, ft3
    vfredmax.vs v0, v16, v0
    vfmv.f.s ft0, v0
    fdiv.s ft1, ft0, ft4
    fsw ft1, 0(a3)
    fmv.s ft2, ft3
    feq.s t2, ft1, ft3
    bnez t2, 2f
    fdiv.s ft2, ft5, ft1
2:
    vfmul.vf v8, v8, ft2
    vfcvt.x.f.v v8, v8
    vmv.s.x v0, zero
    vredsum.vs v0, v8, v0
    vmv.x.s t3, v0
    sw t3, 0(a4)
    vsetvli zero, t0, e16, m4, ta, ma
    vncvt.x.x.w v16, v8
    vsetvli zero, t0, e8, m2, ta, ma
    vncvt.x.x.w v24, v16
    vse8.v v24, (a2)
    addi a0, a0, 128
    addi a2, a2, 32
    addi a3, a3, 4
    addi a4, a4, 4
    addi a1, a1, -1
    bnez a1, 1b
3:
    ret
    .size skyla_rv_quantize_q8, . - skyla_rv_quantize_q8
    .option pop
