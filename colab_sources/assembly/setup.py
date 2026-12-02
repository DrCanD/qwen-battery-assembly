from pathlib import Path
import datetime, hashlib, json, os, platform, shutil, subprocess, sys, zipfile
from huggingface_hub import snapshot_download

base = Path('/content/drive/MyDrive/Research/Qwen_Batarya_SoC_SoH/runs')
out = base / 'ASM_Qwen_SoC_SoH_v1'
work = Path('/content/battery_asm_v1')
out.mkdir(exist_ok=True, parents=True)
work.mkdir(exist_ok=True)
repo = work / 'llm.asm'
hf_rev = 'c1899de289a04d12100db370d81485cdf75e47ca'
def run(args, **kw):
    print('+', *map(str, args), flush=True)
    return subprocess.run(list(map(str,args)), check=True, **kw)
def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def save(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2))
    temp.replace(path)
def output(args):
    p=subprocess.run(args,text=True,capture_output=True)
    return p.stdout.strip() if p.returncode==0 else p.stderr.strip()
locks = {name:digest(base / sub / 'model_lock.json') for name,sub in
         [('XJTU','XJTU_iki_hedef_bir_puan_v1'),('KIT','KIT_WLTP_iki_hedef_v1')]}
inventory = {'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(), 'platform':platform.platform(),
    'cpu':output(['lscpu']), 'affinity':sorted(os.sched_getaffinity(0)),
    'cgroup_cpu':Path('/sys/fs/cgroup/cpu.max').read_text().strip() if Path('/sys/fs/cgroup/cpu.max').is_file() else None,
    'gpu':output(['nvidia-smi','--query-gpu=name,memory.total','--format=csv,noheader']) if shutil.which('nvidia-smi') else None,
    'rapl':[str(p) for p in Path('/sys/devices/virtual/powercap').rglob('energy_uj') if os.access(p,os.R_OK)],
    'locks':locks}
save(out/'environment.json', inventory)
if not (repo/'.git').is_dir():
    run(['git','clone','--depth','1','--filter=blob:none','--sparse','https://github.com/alesha-pro/llm.asm.git',repo])
run(['git','-C',repo,'sparse-checkout','set','01-qwen3-inference','shared','scripts'])
pin = out/'upstream.json'
if pin.exists():
    commit=json.loads(pin.read_text())['commit']
    if output(['git','-C',str(repo),'rev-parse','HEAD'])!=commit:
        run(['git','-C',repo,'fetch','--depth','1','origin',commit])
        run(['git','-C',repo,'checkout','--detach',commit])
else:
    commit=output(['git','-C',str(repo),'rev-parse','HEAD'])
    required='677cd6c893ae884842c21d3776f44d4b0663148d'
    if commit!=required:
        run(['git','-C',repo,'fetch','--depth','1','origin',required]); run(['git','-C',repo,'checkout','--detach',required]); commit=required
    assert commit==required
    save(pin,{'commit':commit,'huggingface':hf_rev,'repo':'https://github.com/alesha-pro/llm.asm','locks':locks})
source=out/'upstream_source.zip'
with zipfile.ZipFile(source.with_suffix('.partial'),'w',compression=zipfile.ZIP_DEFLATED) as z:
    for p in (repo/'01-qwen3-inference').rglob('*'):
        if p.is_file() and p.stat().st_size<3_000_000: z.write(p,p.relative_to(repo))
    for folder in ['shared','scripts']:
        for p in (repo/folder).rglob('*'):
            if p.is_file() and p.suffix in ['.py','.asm','.inc','.sh'] and p.stat().st_size<500000: z.write(p,p.relative_to(repo))
    for p in [repo/'LICENSE',repo/'Makefile']:
        if p.is_file():z.write(p,p.name)
source.with_suffix('.partial').replace(source)
print('SOURCE_READY',commit,source.stat().st_size,flush=True)
if not shutil.which('nasm'):
    run(['apt-get','-qq','update'])
    run(['apt-get','-qq','install','-y','nasm'])
hf=Path(snapshot_download('Qwen/Qwen3-0.6B',revision=hf_rev,allow_patterns=['*.safetensors','*.json','*.txt','*.model']))
(work/'hf_path.txt').write_text(str(hf))
w=work/'qwen_q8.asmbin'; persistent=out/w.name
if not w.is_file():
    if persistent.is_file(): shutil.copyfile(persistent,w)
    else:
        export=next(p for p in [repo/'01-qwen3-inference/scripts/export_weights.py',repo/'scripts/export_weights.py'] if p.is_file())
        run([sys.executable,export,'--model-dir',hf,'--out',w.with_suffix('.building'),'--scale-dtype','fp16'])
        w.with_suffix('.building').replace(w)
        shutil.copyfile(w,persistent.with_suffix('.building'))
        persistent.with_suffix('.building').replace(persistent)
assert digest(w)=='14dc92c18dfd4182be6627558f716b9e7c5ebf9bc657b0ff700304e5a6502796'
save(out/'setup_complete.json',dict(commit=commit,weights_sha256=digest(w),weights_bytes=w.stat().st_size,
     hf_revision=hf_rev,nasm=output(['nasm','-v']),source_sha256=digest(source),locks=locks))
print('SETUP_COMPLETE',flush=True)

