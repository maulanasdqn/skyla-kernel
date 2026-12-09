# float skyla_x86_dot_q4k(const uint8_t *qs, const int8_t *xq, const float *scales)
#
# The dot product of one Q4_K super-block (256 values) with an int8 vector,
# without the block minimums. Each 32 bytes of qs hold two sub-blocks of 32
# values: the low nibbles, then the high nibbles. scales[j] is d * sc[j]
# times the vector scale of sub-block j. The nibbles are unsigned, so
# vpmaddubsw multiplies them by x directly. Each sub-block adds its 8 int32
# sums, times its scale, to an 8-lane float accumulator, and one horizontal
# sum ends the super-block.
# System V calling convention: qs in rdi, xq in rsi, scales in rdx.

    .text
    .globl skyla_x86_dot_q4k
    .p2align 4
skyla_x86_dot_q4k:
    vxorps ymm0, ymm0, ymm0
    mov eax, 0x0f0f0f0f
    vmovd xmm14, eax
    vpbroadcastd ymm14, xmm14
    vpcmpeqw ymm15, ymm15, ymm15
    vpsrlw ymm15, ymm15, 15
    mov ecx, 4
.Lq4k_loop:
    vmovdqu ymm1, [rdi]
    vpand ymm2, ymm1, ymm14
    vpsrlw ymm3, ymm1, 4
    vpand ymm3, ymm3, ymm14
    vpmaddubsw ymm2, ymm2, [rsi]
    vpmaddwd ymm2, ymm2, ymm15
    vcvtdq2ps ymm2, ymm2
    vbroadcastss ymm4, dword ptr [rdx]
    vfmadd231ps ymm0, ymm2, ymm4
    vpmaddubsw ymm3, ymm3, [rsi + 32]
    vpmaddwd ymm3, ymm3, ymm15
    vcvtdq2ps ymm3, ymm3
    vbroadcastss ymm4, dword ptr [rdx + 4]
    vfmadd231ps ymm0, ymm3, ymm4
    add rdi, 32
    add rsi, 64
    add rdx, 8
    dec ecx
    jnz .Lq4k_loop
    vextractf128 xmm1, ymm0, 1
    vaddps xmm0, xmm0, xmm1
    vmovhlps xmm1, xmm0, xmm0
    vaddps xmm0, xmm0, xmm1
    vmovshdup xmm1, xmm0
    vaddss xmm0, xmm0, xmm1
    vzeroupper
    ret
