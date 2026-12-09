# float skyla_rv_dot_q8_0(const uint8_t *row, const float *x,
#                         const float *scales, size_t blocks)
#
# The dot product of a Q8_0 row with x. A block is an f16 scale and 32 int8
# values (34 bytes). scales[b] is the f32 scale of block b, so the kernel
# needs no half-precision extension. Each lane keeps its own sum, and one
# reduction ends it.

    .option push
    .option arch, +v
    .text
    .globl skyla_rv_dot_q8_0
    .p2align 2
    .type skyla_rv_dot_q8_0, @function
skyla_rv_dot_q8_0:
    li t0, 32
    vsetvli zero, t0, e32, m8, ta, ma
    vmv.v.i v8, 0
    beqz a3, 2f
1:
    flw ft0, 0(a2)
    addi t1, a0, 2
    vsetvli zero, t0, e8, m2, ta, ma
    vle8.v v0, (t1)
    vsetvli zero, t0, e32, m8, ta, ma
    vsext.vf4 v24, v0
    vfcvt.f.x.v v24, v24
    vle32.v v16, (a1)
    vfmul.vv v24, v24, v16
    vfmacc.vf v8, ft0, v24
    addi a0, a0, 34
    addi a1, a1, 128
    addi a2, a2, 4
    addi a3, a3, -1
    bnez a3, 1b
2:
    fmv.w.x ft1, zero
    vfmv.s.f v16, ft1
    vfredusum.vs v16, v8, v16
    vfmv.f.s fa0, v16
    ret
    .size skyla_rv_dot_q8_0, . - skyla_rv_dot_q8_0
    .option pop
