# void skyla_x86_dot_q8_0_many(const uint8_t *row, const int8_t *xq, size_t stride,
#                              size_t tokens, const float *wd, const float *xd,
#                              size_t blocks, float *out)
#
# One Q8_0 row times `tokens` int8 vectors. Vector t starts at xq + t * stride
# and its block scales at xd + t * stride / 32. wd[b] is the f32 scale of row
# block b. out holds an 8-lane accumulator for each vector, 32 bytes apart,
# and starts at zero. The kernel loads each row block once and adds its
# product with each vector to that vector's accumulator, as
# skyla_x86_dot_q8_0 does. At the end, it leaves the sum of each
# accumulator in its first lane.
# System V calling convention: row in rdi, xq in rsi, stride in rdx, tokens
# in rcx, wd in r8, xd in r9, blocks and out on the stack.

    .text
    .globl skyla_x86_dot_q8_0_many
    .p2align 4
skyla_x86_dot_q8_0_many:
    mov r10, [rsp + 8]
    mov r11, [rsp + 16]
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r15, rdx
    shr r15, 3
    vpcmpeqw ymm15, ymm15, ymm15
    vpsrlw ymm15, ymm15, 15
.Lq80m_block:
    test r10, r10
    jz .Lq80m_sum
    vmovdqu ymm1, [rdi + 2]
    vpabsb ymm9, ymm1
    vmovss xmm10, dword ptr [r8]
    mov rbx, rsi
    mov r12, r9
    mov r13, r11
    mov r14, rcx
.Lq80m_token:
    vmovdqu ymm2, [rbx]
    vpsignb ymm3, ymm2, ymm1
    vpmaddubsw ymm3, ymm9, ymm3
    vpmaddwd ymm3, ymm3, ymm15
    vcvtdq2ps ymm3, ymm3
    vmulss xmm6, xmm10, dword ptr [r12]
    vbroadcastss ymm6, xmm6
    vmovups ymm7, [r13]
    vfmadd231ps ymm7, ymm3, ymm6
    vmovups [r13], ymm7
    add rbx, rdx
    add r12, r15
    add r13, 32
    dec r14
    jnz .Lq80m_token
    add rdi, 34
    add rsi, 32
    add r8, 4
    add r9, 4
    dec r10
    jmp .Lq80m_block
.Lq80m_sum:
    mov r13, r11
    mov r14, rcx
.Lq80m_hsum:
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
    jnz .Lq80m_hsum
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    vzeroupper
    ret
