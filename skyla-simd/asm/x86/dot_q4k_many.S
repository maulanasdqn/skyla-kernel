# void skyla_x86_dot_q4k_many(const uint8_t *qs, const int8_t *xq, size_t stride,
#                             size_t tokens, const float *ws, const float *xd,
#                             float *out)
#
# One Q4_K super-block times `tokens` int8 vectors, without the block
# minimums. Vector t starts at xq + t * stride and its block scales at
# xd + t * stride / 32. ws[j] is d * sc[j] of sub-block j. out holds an
# 8-lane accumulator for each vector, 32 bytes apart, and starts at zero.
# The kernel splits each 32 bytes of qs into nibbles once and adds the
# products with each vector to its accumulator, as skyla_x86_dot_q4k does.
# At the end, it leaves the sum of each accumulator in its first lane.
# System V calling convention: qs in rdi, xq in rsi, stride in rdx, tokens
# in rcx, ws in r8, xd in r9, out on the stack.

    .text
    .globl skyla_x86_dot_q4k_many
    .p2align 4
skyla_x86_dot_q4k_many:
    mov r11, [rsp + 8]
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r15, rdx
    shr r15, 3
    mov eax, 0x0f0f0f0f
    vmovd xmm14, eax
    vpbroadcastd ymm14, xmm14
    vpcmpeqw ymm15, ymm15, ymm15
    vpsrlw ymm15, ymm15, 15
    mov r10d, 4
.Lq4km_chunk:
    vmovdqu ymm1, [rdi]
    vpand ymm8, ymm1, ymm14
    vpsrlw ymm9, ymm1, 4
    vpand ymm9, ymm9, ymm14
    vmovss xmm10, dword ptr [r8]
    vmovss xmm11, dword ptr [r8 + 4]
    mov rbx, rsi
    mov r12, r9
    mov r13, r11
    mov r14, rcx
.Lq4km_token:
    vpmaddubsw ymm2, ymm8, [rbx]
    vpmaddwd ymm2, ymm2, ymm15
    vcvtdq2ps ymm2, ymm2
    vpmaddubsw ymm3, ymm9, [rbx + 32]
    vpmaddwd ymm3, ymm3, ymm15
    vcvtdq2ps ymm3, ymm3
    vmulss xmm4, xmm10, dword ptr [r12]
    vbroadcastss ymm4, xmm4
    vmulss xmm5, xmm11, dword ptr [r12 + 4]
    vbroadcastss ymm5, xmm5
    vmovups ymm7, [r13]
    vfmadd231ps ymm7, ymm2, ymm4
    vfmadd231ps ymm7, ymm3, ymm5
    vmovups [r13], ymm7
    add rbx, rdx
    add r12, r15
    add r13, 32
    dec r14
    jnz .Lq4km_token
    add rdi, 32
    add rsi, 64
    add r8, 8
    add r9, 8
    dec r10d
    jnz .Lq4km_chunk
    mov r13, r11
    mov r14, rcx
.Lq4km_hsum:
    vmovups ymm0, [r13]
    vextractf128 xmm1, ymm0, 1
    vaddps xmm0, xmm0, xmm1
    vmovhlps xmm1, xmm0, xmm0
    vaddps xmm0, xmm0, xmm1
    vmovshdup xmm1, xmm0
    vaddss xmm0, xmm0, xmm1
    vmovss dword ptr [r13], xmm0
    add r13, 32
    dec r14
    jnz .Lq4km_hsum
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    vzeroupper
    ret
