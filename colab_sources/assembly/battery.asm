bits 64
default rel
%include "constants.inc"
extern g_ctx, model_init, model_free, tp_init, tp_shutdown, parse_u64
extern transformer_forward, sys_write_all, sys_exit_group
global _start, battery_mid
section .text
_start:
    cmp qword [rsp],3
    jne .error
    mov r12,[rsp+16]
    mov r13,[rsp+24]
    and rsp,-16
    mov rdi,r12
    mov esi,8
    call model_init
    test rax,rax
    js .error
    cmp qword [rel g_ctx+CTX_DIM],1024
    jne .error
    cmp qword [rel g_ctx+CTX_N_LAYERS],28
    jne .error
    mov rdi,r13
    call parse_u64
    mov rdi,rax
    call tp_init
.row:
    xor r12d,r12d
.read:
    xor eax,eax
    xor edi,edi
    lea rsi,[rel input]
    add rsi,r12
    mov edx,32768
    sub rdx,r12
    syscall
    cmp rax,-4
    je .read
    test rax,rax
    js .error
    jz .endinput
    add r12,rax
    cmp r12,32768
    jb .read
    xor r13d,r13d
.token:
    mov r14,r13
    shl r14,12
    lea rdi,[rel input]
    add rdi,r14
    mov rsi,r13
    mov edx,1
    call transformer_forward
    lea rdi,[rel final_states]
    add rdi,r14
    mov rsi,[rel g_ctx+CTX_BUF_X]
    mov ecx,1024
    rep movsd
    inc r13
    cmp r13,8
    jb .token
    mov edi,1
    lea rsi,[rel final_states]
    mov edx,36864
    call sys_write_all
    test rax,rax
    js .error
    jmp .row
.endinput:
    test r12,r12
    jnz .error
    call tp_shutdown
    call model_free
    xor edi,edi
    jmp sys_exit_group
.error:
    mov edi,2
    jmp sys_exit_group
section .bss align=64
input: resd 8192
final_states: resd 8192
battery_mid: resd 1024
