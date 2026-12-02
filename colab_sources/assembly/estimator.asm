bits 64
default rel
%include "constants.inc"
%include "deployment.inc"
global _start,battery_mid
extern model_init,model_free,tp_init,tp_shutdown,transformer_forward,g_ctx,sys_write_all,sys_exit_group,exp_f64,str_eq
section .text
_start:
    cmp qword [rsp],3
    je .head_only
    cmp qword [rsp],2
    jne .bad
    mov rdi,[rsp+16]
    and rsp,-16
    mov esi,8
    call model_init
    test rax,rax
    js .bad
    mov edi,1
    call tp_init
    jmp .row
.head_only:
    mov rdi,[rsp+24]
    and rsp,-16
    lea rsi,[rel flag_hidden]
    call str_eq
    test eax,eax
    jz .bad
    mov dword [rel head_only],1
.row:
    xor r12d,r12d
    lea r14,[rel observation]
    mov r15d,(N_INPUT+1)*4
    cmp dword [rel head_only],0
    je .read
    lea r14,[rel hidden_input]
    mov r15d,(3*432+1)*4
.read:
    xor eax,eax
    xor edi,edi
    mov rsi,r14
    add rsi,r12
    mov rdx,r15
    sub rdx,r12
    syscall
    cmp rax,-4
    je .read
    test rax,rax
    js .bad
    jz .eof
    add r12,rax
    cmp r12,r15
    jb .read
    mov qword [rel capacity_sum],0
    xor r12d,r12d
    cmp dword [rel head_only],0
    je .seed
.cached_seed:
    imul rax,r12,432*4
    lea rsi,[rel hidden_input]
    add rsi,rax
    lea rdi,[rel features]
    mov ecx,432
    rep movsd
    mov rdi,r12
    call regression
    vaddsd xmm0,xmm0,[rel capacity_sum]
    vmovsd [rel capacity_sum],xmm0
    inc r12
    cmp r12,3
    jb .cached_seed
    mov eax,[rel hidden_input+3*432*4]
    mov [rel observation+N_INPUT*4],eax
    jmp .finish
.seed:
    lea rdi,[rel mean_state]
    xor eax,eax
    mov ecx,1024
    rep stosd
    xor r13d,r13d
    xor r14d,r14d
.group:
    mov r15,r13
    shl r15,12
    cmp r13,7
    je .terminal
    lea rax,[rel input_dims]
    mov edx,[rax+r13*4]
    mov rbp,rdx
    lea rdi,[rel observation]
    lea rdi,[rdi+r14*4]
    imul rax,r12,7
    add rax,r13
    lea rsi,[rel proj_ptr]
    mov rsi,[rsi+rax*8]
    lea rcx,[rel vector]
    mov r8d,1024
    call linear_f32
    add r14,rbp
    lea rdi,[rel vector]
    lea rsi,[rel token_bank]
    add rsi,r15
    xor ecx,ecx
.round:
    vmovups ymm0,[rdi+rcx*4]
    vaddps ymm0,ymm0,[rsi+rcx*4]
    vcvtps2ph xmm1,ymm0,0
    vcvtph2ps ymm0,xmm1
    vmovups [rdi+rcx*4],ymm0
    add ecx,8
    cmp ecx,1024
    jb .round
    jmp .forward
.terminal:
    lea rdi,[rel token_bank+7*4096]
.forward:
    mov rsi,r13
    mov edx,1
    call transformer_forward
    cmp r13,7
    je .read_states
    lea rdi,[rel mean_state]
    mov rsi,[rel g_ctx+CTX_BUF_X]
    xor ecx,ecx
.add_mean:
    vmovups ymm0,[rsi+rcx*4]
    vaddps ymm0,ymm0,[rdi+rcx*4]
    vmovups [rdi+rcx*4],ymm0
    add ecx,8
    cmp ecx,1024
    jb .add_mean
    inc r13
    jmp .group
.read_states:
    lea rdi,[rel mean_state]
    vbroadcastss ymm1,[rel inv_seven]
    xor ecx,ecx
.mean_div:
    vmovups ymm0,[rdi+rcx*4]
    vmulps ymm0,ymm0,ymm1
    vmovups [rdi+rcx*4],ymm0
    add ecx,8
    cmp ecx,1024
    jb .mean_div
    xor r13d,r13d
.read_projection:
    mov rdi,[rel g_ctx+CTX_BUF_X]
    test r13,r13
    jz .norm
    lea rdi,[rel mean_state]
    cmp r13,1
    je .norm
    lea rdi,[rel battery_mid]
.norm:
    call normalize
    lea rdi,[rel normalized]
    imul rax,r12,3
    add rax,r13
    lea rsi,[rel read_ptr]
    mov rsi,[rsi+rax*8]
    mov edx,1024
    imul rax,r13,576
    lea rcx,[rel features]
    add rcx,rax
    mov r8d,144
    call linear_f32
    inc r13
    cmp r13,3
    jb .read_projection
    mov rdi,r12
    call regression
    vaddsd xmm0,xmm0,[rel capacity_sum]
    vmovsd [rel capacity_sum],xmm0
    inc r12
    cmp r12,3
    jb .seed
.finish:
    vdivsd xmm0,xmm0,[rel three]
    vmovsd [rel predictions+8],xmm0
    vmaxsd xmm0,xmm0,[rel min_health]
    vminsd xmm0,xmm0,[rel max_health]
    vmulsd xmm0,xmm0,[rel nominal_ah]
    vcvtss2sd xmm1,xmm1,[rel observation+N_INPUT*4]
    vdivsd xmm1,xmm1,xmm0
    vmovsd xmm0,[rel one]
    vsubsd xmm0,xmm0,xmm1
    vxorpd xmm2,xmm2,xmm2
    vmaxsd xmm0,xmm0,xmm2
    vminsd xmm0,xmm0,[rel one]
    vmovsd [rel predictions],xmm0
    mov edi,1
    lea rsi,[rel predictions]
    mov edx,16
    call sys_write_all
    test rax,rax
    js .bad
    jmp .row
.eof:
    test r12,r12
    jnz .bad
    cmp dword [rel head_only],0
    jne .exit_ok
    call tp_shutdown
    call model_free
.exit_ok:
    xor edi,edi
    jmp sys_exit_group
.bad:
    mov edi,2
    jmp sys_exit_group

; Matrix is stored row-major. dst = input @ weight, eight output channels at a time.
; rdi=input, rsi=matrix, rdx=input dim, rcx=output, r8=output dim (multiple of 8).
linear_f32:
    vxorps ymm0,ymm0,ymm0
    xor eax,eax
.clear:
    vmovups [rcx+rax*4],ymm0
    add eax,8
    cmp rax,r8
    jb .clear
    xor r9d,r9d
.each:
    vbroadcastss ymm1,[rdi+r9*4]
    xor eax,eax
.out:
    vmovups ymm0,[rcx+rax*4]
    vfmadd231ps ymm0,ymm1,[rsi+rax*4]
    vmovups [rcx+rax*4],ymm0
    add eax,8
    cmp rax,r8
    jb .out
    lea rsi,[rsi+r8*4]
    inc r9
    cmp r9,rdx
    jb .each
    ret

; Population layer normalization of a single 1,024-coordinate state.
normalize:
    vxorps ymm0,ymm0,ymm0
    xor ecx,ecx
.sum:
    vaddps ymm0,ymm0,[rdi+rcx*4]
    add ecx,8
    cmp ecx,1024
    jb .sum
    vextractf128 xmm1,ymm0,1
    vaddps xmm0,xmm0,xmm1
    vhaddps xmm0,xmm0,xmm0
    vhaddps xmm0,xmm0,xmm0
    vmulss xmm0,xmm0,[rel inv_dim]
    vbroadcastss ymm0,xmm0
    lea rsi,[rel normalized]
    vxorps ymm1,ymm1,ymm1
    xor ecx,ecx
.var:
    vmovups ymm2,[rdi+rcx*4]
    vsubps ymm2,ymm2,ymm0
    vmovups [rsi+rcx*4],ymm2
    vfmadd231ps ymm1,ymm2,ymm2
    add ecx,8
    cmp ecx,1024
    jb .var
    vextractf128 xmm2,ymm1,1
    vaddps xmm1,xmm1,xmm2
    vhaddps xmm1,xmm1,xmm1
    vhaddps xmm1,xmm1,xmm1
    vmulss xmm1,xmm1,[rel inv_dim]
    vaddss xmm1,xmm1,[rel eps]
    vsqrtss xmm1,xmm1,xmm1
    vmovss xmm0,[rel one_f]
    vdivss xmm0,xmm0,xmm1
    vbroadcastss ymm0,xmm0
    xor ecx,ecx
.scale:
    vmulps ymm1,ymm0,[rsi+rcx*4]
    vmovups [rsi+rcx*4],ymm1
    add ecx,8
    cmp ecx,1024
    jb .scale
    ret

; rdi=seed index. Return linear + optional RBF readout in xmm0, using double.
regression:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi
    lea rdx,[rel mu_ptr]
    mov rdx,[rdx+r12*8]
    lea rsi,[rel sd_ptr]
    mov rsi,[rsi+r12*8]
    lea rcx,[rel lin_ptr]
    mov rcx,[rcx+r12*8]
    lea r8,[rel features]
    lea r9,[rel standard]
    lea rax,[rel bias_vals]
    vmovsd xmm3,[rax+r12*8]
    xor eax,eax
.z:
    vcvtss2sd xmm0,xmm0,[r8+rax*4]
    vsubsd xmm0,xmm0,[rdx+rax*8]
    vdivsd xmm0,xmm0,[rsi+rax*8]
    vmaxsd xmm0,xmm0,[rel minus8]
    vminsd xmm0,xmm0,[rel plus8]
    vmovsd [r9+rax*8],xmm0
    vfmadd231sd xmm3,xmm0,[rcx+rax*8]
    inc eax
    cmp eax,432
    jb .z
    vmovsd [rel reg_sum],xmm3
    lea rax,[rel counts]
    mov r15d,[rax+r12*4]
    lea rax,[rel centers_ptr]
    mov r14,[rax+r12*8]
    lea rax,[rel coef_ptr]
    mov r13,[rax+r12*8]
    xor ebx,ebx
.rbf:
    cmp ebx,r15d
    jae .end
    lea r8,[rel standard]
    vxorpd ymm1,ymm1,ymm1
    xor eax,eax
.dist:
    vmovupd ymm0,[r8+rax*8]
    vsubpd ymm0,ymm0,[r14+rax*8]
    vfmadd231pd ymm1,ymm0,ymm0
    add eax,4
    cmp eax,432
    jb .dist
    vextractf128 xmm0,ymm1,1
    vaddpd xmm0,xmm0,xmm1
    vhaddpd xmm0,xmm0,xmm0
    lea rax,[rel minus_gamma]
    vmulsd xmm0,xmm0,[rax+r12*8]
    call exp_f64
    vmovsd xmm1,[rel reg_sum]
    vfmadd231sd xmm1,xmm0,[r13+rbx*8]
    vmovsd [rel reg_sum],xmm1
    add r14,432*8
    inc ebx
    jmp .rbf
.end:
    vmovsd xmm0,[rel reg_sum]
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
section .rodata align=64
one: dq 1.0
three: dq 3.0
min_health: dq 0.1
max_health: dq 1.4
plus8: dq 8.0
minus8: dq -8.0
one_f: dd 1.0
inv_dim: dd 0.0009765625
inv_seven: dd 0.14285714285714286
eps: dd 0.00001
flag_hidden: db "--hidden",0
section .bss align=64
head_only: resd 1
hidden_input: resd 3*432+1
observation: resd N_INPUT+1
alignb 64
vector: resd 1024
mean_state: resd 1024
normalized: resd 1024
battery_mid: resd 1024
features: resd 432
standard: resq 432
capacity_sum: resq 1
reg_sum: resq 1
predictions: resq 2
