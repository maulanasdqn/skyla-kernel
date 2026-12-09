# float skyla_rv_dot_q8_0(const uint8_t *row, const int8_t *xq,
#                         const float *scales, size_t blocks)
#
# The dot product of a Q8_0 row with an int8 vector. A row block is an f16
# scale and 32 int8 values (34 bytes). scales[b] is the weight scale times
# the vector scale of block b. Each block is one widening multiply and one
# widening sum in integers, then one float multiply-add.

    .option push
    .option arch, +v
    .text
    .globl skyla_rv_dot_q8_0
    .p2align 2
    .type skyla_rv_dot_q8_0, @function
skyla_rv_dot_q8_0:
    li t0, 32
    fmv.w.x fa0, zero
    beqz a3, 2f
    vsetvli zero, t0, e32, m1, ta, ma
    vmv.s.x v1, zero
1:
    addi t1, a0, 2
    vsetvli zero, t0, e8, m2, ta, ma
    vle8.v v2, (t1)
    vle8.v v4, (a1)
    vwmul.vv v8, v2, v4
    vsetvli zero, t0, e16, m4, ta, ma
    vwredsum.vs v12, v8, v1
    vsetvli zero, t0, e32, m1, ta, ma
    vmv.x.s t2, v12
    fcvt.s.w ft0, t2
    flw ft1, 0(a2)
    fmadd.s fa0, ft0, ft1, fa0
    addi a0, a0, 34
    addi a1, a1, 32
    addi a2, a2, 4
    addi a3, a3, -1
    bnez a3, 1b
2:
    ret
    .size skyla_rv_dot_q8_0, . - skyla_rv_dot_q8_0
    .option pop
