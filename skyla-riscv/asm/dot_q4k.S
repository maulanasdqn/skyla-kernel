# float skyla_rv_dot_q4k(const uint8_t *qs, const int8_t *xq, const float *scales)
#
# The dot product of one Q4_K super-block (256 values) with an int8 vector,
# without the block minimums. qs is the 128 bytes of 4-bit values. Each 32
# bytes hold two sub-blocks of 32 values: the low nibbles, then the high
# nibbles. scales[j] is d * sc[j] times the vector scale of sub-block j.
# The caller subtracts the minimums, which need only the block sums of xq.

    .option push
    .option arch, +v
    .text
    .globl skyla_rv_dot_q4k
    .p2align 2
    .type skyla_rv_dot_q4k, @function
skyla_rv_dot_q4k:
    li t0, 32
    li t3, 4
    fmv.w.x fa0, zero
    vsetvli zero, t0, e32, m1, ta, ma
    vmv.s.x v1, zero
1:
    vsetvli zero, t0, e8, m2, ta, ma
    vle8.v v2, (a0)
    vand.vi v4, v2, 15
    vsrl.vi v6, v2, 4
    vle8.v v12, (a1)
    addi t1, a1, 32
    vle8.v v14, (t1)
    vwmul.vv v16, v4, v12
    vwmul.vv v20, v6, v14
    vsetvli zero, t0, e16, m4, ta, ma
    vwredsum.vs v8, v16, v1
    vwredsum.vs v9, v20, v1
    vsetvli zero, t0, e32, m1, ta, ma
    vmv.x.s t1, v8
    vmv.x.s t2, v9
    fcvt.s.w ft0, t1
    fcvt.s.w ft1, t2
    flw ft2, 0(a2)
    flw ft3, 4(a2)
    fmadd.s fa0, ft0, ft2, fa0
    fmadd.s fa0, ft1, ft3, fa0
    addi a0, a0, 32
    addi a1, a1, 64
    addi a2, a2, 8
    addi t3, t3, -1
    bnez t3, 1b
    ret
    .size skyla_rv_dot_q4k, . - skyla_rv_dot_q4k
    .option pop
