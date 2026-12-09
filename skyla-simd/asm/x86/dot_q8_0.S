# float skyla_x86_dot_q8_0(const uint8_t *row, const int8_t *xq,
#                          const float *scales, size_t blocks)
#
# The dot product of a Q8_0 row with an int8 vector. A row block is an f16
# scale and 32 int8 values (34 bytes). scales[b] is the weight scale times
# the vector scale of block b. vpmaddubsw multiplies unsigned by signed
# bytes, so the kernel multiplies |w| by x with the sign of w. Each block
# adds its 8 int32 sums, times its scale, to an 8-lane float accumulator,
# and one horizontal sum ends the row.
# System V calling convention: row in rdi, xq in rsi, scales in rdx,
# blocks in rcx.

    .text
    .globl skyla_x86_dot_q8_0
    .p2align 4
skyla_x86_dot_q8_0:
    vxorps ymm0, ymm0, ymm0
    test rcx, rcx
    jz .Lq80_sum
    vpcmpeqw ymm15, ymm15, ymm15
    vpsrlw ymm15, ymm15, 15
.Lq80_loop:
    vmovdqu ymm1, [rdi + 2]
    vmovdqu ymm2, [rsi]
    vpsignb ymm3, ymm2, ymm1
    vpabsb ymm1, ymm1
    vpmaddubsw ymm1, ymm1, ymm3
    vpmaddwd ymm1, ymm1, ymm15
    vcvtdq2ps ymm1, ymm1
    vbroadcastss ymm2, dword ptr [rdx]
    vfmadd231ps ymm0, ymm1, ymm2
    add rdi, 34
    add rsi, 32
    add rdx, 4
    dec rcx
    jnz .Lq80_loop
.Lq80_sum:
    vextractf128 xmm1, ymm0, 1
    vaddps xmm0, xmm0, xmm1
    vmovhlps xmm1, xmm0, xmm0
    vaddps xmm0, xmm0, xmm1
    vmovshdup xmm1, xmm0
    vaddss xmm0, xmm0, xmm1
    vzeroupper
    ret
