# void skyla_x86_quantize_q8(const float *x, size_t blocks, int8_t *qs,
#                            float *d, int32_t *sums)
#
# Quantizes x to int8 in blocks of 32. For each block, d is amax / 127 and
# sums is the sum of the int8 values. vcvtps2dq rounds to the nearest even,
# as the RISC-V kernel does. The packs work in 128-bit lanes, so vpermq puts
# the values back in order after each one.
# System V calling convention: x in rdi, blocks in rsi, qs in rdx, d in rcx,
# sums in r8.

    .text
    .globl skyla_x86_quantize_q8
    .p2align 4
skyla_x86_quantize_q8:
    test rsi, rsi
    jz .Lq8q_done
    vpcmpeqd ymm15, ymm15, ymm15
    vpsrld ymm15, ymm15, 1
    mov eax, 0x42fe0000
    vmovd xmm14, eax
    mov eax, 0x3f800000
    vmovd xmm13, eax
    vxorps xmm12, xmm12, xmm12
.Lq8q_loop:
    vmovups ymm0, [rdi]
    vmovups ymm1, [rdi + 32]
    vmovups ymm2, [rdi + 64]
    vmovups ymm3, [rdi + 96]
    vandps ymm4, ymm0, ymm15
    vandps ymm5, ymm1, ymm15
    vmaxps ymm4, ymm4, ymm5
    vandps ymm5, ymm2, ymm15
    vmaxps ymm4, ymm4, ymm5
    vandps ymm5, ymm3, ymm15
    vmaxps ymm4, ymm4, ymm5
    vextractf128 xmm5, ymm4, 1
    vmaxps xmm4, xmm4, xmm5
    vmovhlps xmm5, xmm4, xmm4
    vmaxps xmm4, xmm4, xmm5
    vmovshdup xmm5, xmm4
    vmaxss xmm4, xmm4, xmm5
    vdivss xmm5, xmm4, xmm14
    vmovss dword ptr [rcx], xmm5
    vxorps xmm6, xmm6, xmm6
    vucomiss xmm5, xmm12
    je .Lq8q_zero
    vdivss xmm6, xmm13, xmm5
.Lq8q_zero:
    vbroadcastss ymm6, xmm6
    vmulps ymm0, ymm0, ymm6
    vmulps ymm1, ymm1, ymm6
    vmulps ymm2, ymm2, ymm6
    vmulps ymm3, ymm3, ymm6
    vcvtps2dq ymm0, ymm0
    vcvtps2dq ymm1, ymm1
    vcvtps2dq ymm2, ymm2
    vcvtps2dq ymm3, ymm3
    vpaddd ymm4, ymm0, ymm1
    vpaddd ymm5, ymm2, ymm3
    vpaddd ymm4, ymm4, ymm5
    vextracti128 xmm5, ymm4, 1
    vpaddd xmm4, xmm4, xmm5
    vpshufd xmm5, xmm4, 0x4e
    vpaddd xmm4, xmm4, xmm5
    vpshufd xmm5, xmm4, 0xb1
    vpaddd xmm4, xmm4, xmm5
    vmovd eax, xmm4
    mov dword ptr [r8], eax
    vpackssdw ymm0, ymm0, ymm1
    vpermq ymm0, ymm0, 0xd8
    vpackssdw ymm2, ymm2, ymm3
    vpermq ymm2, ymm2, 0xd8
    vpacksswb ymm0, ymm0, ymm2
    vpermq ymm0, ymm0, 0xd8
    vmovdqu [rdx], ymm0
    add rdi, 128
    add rdx, 32
    add rcx, 4
    add r8, 4
    dec rsi
    jnz .Lq8q_loop
.Lq8q_done:
    vzeroupper
    ret
