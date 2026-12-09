# void skyla_x86_dot_q6k_many(const uint8_t *block, const int8_t *xq, size_t stride,
#                             size_t tokens, const float *ws, const float *xd,
#                             float *out)
#
# One Q6_K super-block times `tokens` int8 vectors. Vector t starts at
# xq + t * stride and its block scales at xd + t * stride / 32. ws[s] is
# d * sc[s] of the values 16 s to 16 s + 15. out holds a 4-lane accumulator
# for each vector, 32 bytes apart, and starts at zero. Each group decodes
# its four parts once into xmm8 to xmm11, then adds their products with each
# vector to its accumulator, as skyla_x86_dot_q6k does. At the end, the
# kernel leaves the sum of each accumulator in its first lane.
# System V calling convention: block in rdi, xq in rsi, stride in rdx,
# tokens in rcx, ws in r8, xd in r9, out on the stack.

    .text
    .globl skyla_x86_dot_q6k_many
    .p2align 4

# Decode the four parts of the group at \ql and \qh into xmm8 to xmm11 as
# signed bytes from -32 to 31.
.macro x86q6km_decode ql, qh
    vmovdqu xmm1, [rdi + \ql]
    vmovdqu xmm2, [rdi + \ql + 32]
    vmovdqu xmm3, [rdi + \qh]

    vpand xmm8, xmm1, xmm14
    vpand xmm4, xmm3, xmm13
    vpsllw xmm4, xmm4, 4
    vpor xmm8, xmm8, xmm4
    vpsubb xmm8, xmm8, xmm12

    vpand xmm9, xmm2, xmm14
    vpsrlw xmm4, xmm3, 2
    vpand xmm4, xmm4, xmm13
    vpsllw xmm4, xmm4, 4
    vpor xmm9, xmm9, xmm4
    vpsubb xmm9, xmm9, xmm12

    vpsrlw xmm10, xmm1, 4
    vpand xmm10, xmm10, xmm14
    vpsrlw xmm4, xmm3, 4
    vpand xmm4, xmm4, xmm13
    vpsllw xmm4, xmm4, 4
    vpor xmm10, xmm10, xmm4
    vpsubb xmm10, xmm10, xmm12

    vpsrlw xmm11, xmm2, 4
    vpand xmm11, xmm11, xmm14
    vpsrlw xmm4, xmm3, 6
    vpand xmm4, xmm4, xmm13
    vpsllw xmm4, xmm4, 4
    vpor xmm11, xmm11, xmm4
    vpsubb xmm11, xmm11, xmm12
.endm

# Add the product of part \q with the values at rbx + \x to the accumulator
# xmm0. The scale is ws at byte \sc times the block scale at r12 + \xd.
.macro x86q6km_part q, x, sc, xd
    vmovdqu xmm6, [rbx + \x]
    vpsignb xmm6, xmm6, \q
    vpabsb xmm7, \q
    vpmaddubsw xmm7, xmm7, xmm6
    vpmaddwd xmm7, xmm7, xmm15
    vcvtdq2ps xmm7, xmm7
    vmovss xmm6, dword ptr [r8 + \sc]
    vmulss xmm6, xmm6, dword ptr [r12 + \xd]
    vbroadcastss xmm6, xmm6
    vfmadd231ps xmm0, xmm7, xmm6
.endm

# One group: decode it, then loop over the vectors.
.macro x86q6km_group ql, qh, x, sc, xd
    x86q6km_decode \ql, \qh
    mov rbx, rsi
    mov r12, r9
    mov r13, r11
    mov r14, rcx
.Lq6km_token_\@:
    vmovups xmm0, [r13]
    x86q6km_part xmm8, \x, \sc, \xd
    x86q6km_part xmm9, \x+32, \sc+8, \xd+4
    x86q6km_part xmm10, \x+64, \sc+16, \xd+8
    x86q6km_part xmm11, \x+96, \sc+24, \xd+12
    vmovups [r13], xmm0
    add rbx, rdx
    add r12, r15
    add r13, 32
    dec r14
    jnz .Lq6km_token_\@
.endm

skyla_x86_dot_q6k_many:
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
    vpbroadcastd xmm14, xmm14
    mov eax, 0x03030303
    vmovd xmm13, eax
    vpbroadcastd xmm13, xmm13
    mov eax, 0x20202020
    vmovd xmm12, eax
    vpbroadcastd xmm12, xmm12
    vpcmpeqw xmm15, xmm15, xmm15
    vpsrlw xmm15, xmm15, 15
    x86q6km_group 0, 128, 0, 0, 0
    x86q6km_group 16, 144, 16, 4, 0
    x86q6km_group 64, 160, 128, 32, 16
    x86q6km_group 80, 176, 144, 36, 16
    mov r13, r11
    mov r14, rcx
.Lq6km_hsum:
    vmovups xmm0, [r13]
    vmovhlps xmm1, xmm0, xmm0
    vaddps xmm0, xmm0, xmm1
    vmovshdup xmm1, xmm0
    vaddss xmm0, xmm0, xmm1
    vmovss dword ptr [r13], xmm0
    add r13, 32
    dec r14
    jnz .Lq6km_hsum
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    vzeroupper
    ret
    .purgem x86q6km_decode
    .purgem x86q6km_part
    .purgem x86q6km_group
