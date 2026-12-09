# float skyla_x86_dot_q6k(const uint8_t *block, const int8_t *xq, const float *scales)
#
# The dot product of one Q6_K super-block (210 bytes, 256 values) with an
# int8 vector. scales[s] is d * sc[s] times the vector scale of the values
# 16 s to 16 s + 15. The layout and the group order are the ones of the
# RISC-V kernel: each group takes 16 lanes of l in 128-bit registers, and
# its four parts have one scale each. x86 has no byte shifts, so word shifts
# and masks extract the bit fields. Each part adds its 4 int32 sums, times
# its scale, to a 4-lane float accumulator, and one horizontal sum ends the
# super-block.
# System V calling convention: block in rdi, xq in rsi, scales in rdx.

    .text
    .globl skyla_x86_dot_q6k
    .p2align 4

# Add the product of the signed bytes in \q with xq at \x, times the scale
# at byte \sc of scales, to the accumulator xmm0.
.macro x86q6k_part q, x, sc
    vmovdqu xmm6, [rsi + \x]
    vpsignb xmm6, xmm6, \q
    vpabsb xmm7, \q
    vpmaddubsw xmm7, xmm7, xmm6
    vpmaddwd xmm7, xmm7, xmm15
    vcvtdq2ps xmm7, xmm7
    vbroadcastss xmm6, dword ptr [rdx + \sc]
    vfmadd231ps xmm0, xmm7, xmm6
.endm

# One group at byte offsets \ql and \qh of the block, with its values at \x
# of xq and its first scale at byte \sc.
.macro x86q6k_group ql, qh, x, sc
    vmovdqu xmm1, [rdi + \ql]
    vmovdqu xmm2, [rdi + \ql + 32]
    vmovdqu xmm3, [rdi + \qh]

    vpand xmm4, xmm1, xmm14
    vpand xmm8, xmm3, xmm13
    vpsllw xmm8, xmm8, 4
    vpor xmm4, xmm4, xmm8
    vpsubb xmm4, xmm4, xmm12
    x86q6k_part xmm4, \x, \sc

    vpand xmm4, xmm2, xmm14
    vpsrlw xmm8, xmm3, 2
    vpand xmm8, xmm8, xmm13
    vpsllw xmm8, xmm8, 4
    vpor xmm4, xmm4, xmm8
    vpsubb xmm4, xmm4, xmm12
    x86q6k_part xmm4, \x+32, \sc+8

    vpsrlw xmm4, xmm1, 4
    vpand xmm4, xmm4, xmm14
    vpsrlw xmm8, xmm3, 4
    vpand xmm8, xmm8, xmm13
    vpsllw xmm8, xmm8, 4
    vpor xmm4, xmm4, xmm8
    vpsubb xmm4, xmm4, xmm12
    x86q6k_part xmm4, \x+64, \sc+16

    vpsrlw xmm4, xmm2, 4
    vpand xmm4, xmm4, xmm14
    vpsrlw xmm8, xmm3, 6
    vpand xmm8, xmm8, xmm13
    vpsllw xmm8, xmm8, 4
    vpor xmm4, xmm4, xmm8
    vpsubb xmm4, xmm4, xmm12
    x86q6k_part xmm4, \x+96, \sc+24
.endm

skyla_x86_dot_q6k:
    vxorps xmm0, xmm0, xmm0
    mov eax, 0x0f0f0f0f
    vmovd xmm14, eax
    vpbroadcastd xmm14, xmm14
    mov eax, 0x03030303
    vmovd xmm13, eax
    vpbroadcastd xmm13, xmm13
    mov eax, 0x20202020
    vmovd xmm12, eax
    vpbroadcastd xmm12, xmm12
    vpcmpeqw xmm15, xmm15, xmm15
    vpsrlw xmm15, xmm15, 15
    x86q6k_group 0, 128, 0, 0
    x86q6k_group 16, 144, 16, 4
    x86q6k_group 64, 160, 128, 32
    x86q6k_group 80, 176, 144, 36
    vmovhlps xmm1, xmm0, xmm0
    vaddps xmm0, xmm0, xmm1
    vmovshdup xmm1, xmm0
    vaddss xmm0, xmm0, xmm1
    vzeroupper
    ret
    .purgem x86q6k_part
    .purgem x86q6k_group
