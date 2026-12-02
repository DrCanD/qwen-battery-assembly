"""Build the battery entry point on the pinned upstream transformer."""
from pathlib import Path
import hashlib, json, subprocess
HERE=Path(__file__).resolve().parent
WORK=Path('/content/battery_asm_v1')
OUT=Path('/content/drive/MyDrive/Research/Qwen_Batarya_SoC_SoH/runs/ASM_Qwen_SoC_SoH_v1')
COMMIT='677cd6c893ae884842c21d3776f44d4b0663148d'
def build():
    repo=WORK/'llm.asm'; shared=repo/'shared'
    assert subprocess.check_output(['git','-C',repo,'rev-parse','HEAD'],text=True).strip()==COMMIT
    src=(shared/'transformer.asm').read_text().replace('global g_ctx','extern battery_mid\nglobal g_ctx',1)
    start=src.index('    ; 1. Embedding lookup:'); end=src.index('    ; 2. Compute RoPE',start)
    src=src[:start]+'''    ; Use the exact eight numeric input embeddings of the frozen battery encoder.
    mov rsi,rdi
    mov rdi,[rbx+CTX_BUF_X]
    mov rcx,[rbx+CTX_DIM]
    rep movsd
'''+src[end:]
    needle='    inc     qword [rsp + 16]\n    jmp     .layer_lp'
    assert src.count(needle)==1
    src=src.replace(needle,'''    cmp qword [rsp+16],13
    jne .battery_no_mid
    cmp qword [rsp+0],7
    jne .battery_no_mid
    lea rdi,[rel battery_mid]
    mov rsi,[rbx+CTX_BUF_X]
    mov rcx,[rbx+CTX_DIM]
    rep movsd
.battery_no_mid:
'''+needle)
    start=src.index('    mov     rdi, [rbx + CTX_EMB_PTR]    ; tied embeddings!')
    end=src.index('.done:',start)
    src=src[:start]+src[end:]
    obj=WORK/'battery_build';obj.mkdir(exist_ok=True)
    (obj/'transformer.asm').write_text(src)
    files=[shared/(s+'.asm') for s in ['syscalls','math','matmul','threads','tokenizer']]+[obj/'transformer.asm',HERE/'battery.asm']
    objects=[]
    for s in files:
        output=obj/(s.stem+'.o')
        subprocess.run(['nasm','-f','elf64','-DFAST_Q8=1','-I'+str(shared)+'/',s,'-o',output],check=True)
        objects.append(output)
    exe=obj/'battery-asm'
    subprocess.run(['ld','--gc-sections','-s','-z','noexecstack','-z','noseparate-code',*objects,'-o',exe],check=True)
    return exe
