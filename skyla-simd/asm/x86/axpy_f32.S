# void skyla_x86_axpy_f32(float *y, float a, const float *x, size_t n)
#
# y += a * x for f32 vectors of any length.
# System V calling convention: y in rdi, a in xmm0, x in rsi, n in rdx.

    .text
    .globl skyla_x86_axpy_f32
    .p2align 4
skyla_x86_axpy_f32:
    vbroadcastss ymm0, xmm0
.Laxpy_8:
    cmp rdx, 8
    jb .Laxpy_1
    vmovups ymm1, [rdi]
    vfmadd231ps ymm1, ymm0, [rsi]
    vmovups [rdi], ymm1
    add rdi, 32
    add rsi, 32
    sub rdx, 8
    jmp .Laxpy_8
.Laxpy_1:
    test rdx, rdx
    jz .Laxpy_done
    vmovss xmm1, dword ptr [rdi]
    vfmadd231ss xmm1, xmm0, dword ptr [rsi]
    vmovss dword ptr [rdi], xmm1
    add rdi, 4
    add rsi, 4
    dec rdx
    jmp .Laxpy_1
.Laxpy_done:
    vzeroupper
    ret
