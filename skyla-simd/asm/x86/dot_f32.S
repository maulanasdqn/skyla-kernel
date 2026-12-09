# float skyla_x86_dot_f32(const float *a, const float *b, size_t n)
#
# The dot product of two f32 vectors of any length, with four 8-lane sums.
# System V calling convention: a in rdi, b in rsi, n in rdx.

    .text
    .globl skyla_x86_dot_f32
    .p2align 4
skyla_x86_dot_f32:
    vxorps ymm0, ymm0, ymm0
    vxorps ymm1, ymm1, ymm1
    vxorps ymm2, ymm2, ymm2
    vxorps ymm3, ymm3, ymm3
.Ldotf32_32:
    cmp rdx, 32
    jb .Ldotf32_8
    vmovups ymm4, [rdi]
    vfmadd231ps ymm0, ymm4, [rsi]
    vmovups ymm4, [rdi + 32]
    vfmadd231ps ymm1, ymm4, [rsi + 32]
    vmovups ymm4, [rdi + 64]
    vfmadd231ps ymm2, ymm4, [rsi + 64]
    vmovups ymm4, [rdi + 96]
    vfmadd231ps ymm3, ymm4, [rsi + 96]
    add rdi, 128
    add rsi, 128
    sub rdx, 32
    jmp .Ldotf32_32
.Ldotf32_8:
    cmp rdx, 8
    jb .Ldotf32_sum
    vmovups ymm4, [rdi]
    vfmadd231ps ymm0, ymm4, [rsi]
    add rdi, 32
    add rsi, 32
    sub rdx, 8
    jmp .Ldotf32_8
.Ldotf32_sum:
    vaddps ymm0, ymm0, ymm1
    vaddps ymm2, ymm2, ymm3
    vaddps ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps xmm0, xmm0, xmm1
    vmovhlps xmm1, xmm0, xmm0
    vaddps xmm0, xmm0, xmm1
    vmovshdup xmm1, xmm0
    vaddss xmm0, xmm0, xmm1
.Ldotf32_tail:
    test rdx, rdx
    jz .Ldotf32_done
    vmovss xmm1, dword ptr [rdi]
    vfmadd231ss xmm0, xmm1, dword ptr [rsi]
    add rdi, 4
    add rsi, 4
    dec rdx
    jmp .Ldotf32_tail
.Ldotf32_done:
    vzeroupper
    ret
