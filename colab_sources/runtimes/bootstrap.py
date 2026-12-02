"""Prepare the fixed model and build the official llama.cpp CPU library in Colab."""
from pathlib import Path
import concurrent.futures, hashlib, json, os, platform, shutil, subprocess, time, zipfile
W=Path(os.environ.get('BATTERY_EDGE_WORK', '/content/battery_edge_v1'))
O=Path(os.environ.get('BATTERY_EDGE_OUTPUT', '/content/drive/MyDrive/Research/Qwen_Batarya_SoC_SoH/runs/Edge_Qwen_Runtime_v1'))
OLD=O.parent/'ASM_Qwen_SoC_SoH_v1'
R=W/'llama.cpp'
def save(path, obj):
    tmp=path.with_suffix(path.suffix+'.partial')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)); tmp.replace(path)
def sha(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def run(args, **kwargs):
    print('+',*map(str,args),flush=True)
    return subprocess.run(list(map(str,args)),check=True,**kwargs)
def capture(args):
    return subprocess.check_output(list(map(str,args)),text=True).strip()
def files():
    targets={'qwen_q8.asmbin':'14dc92c18dfd4182be6627558f716b9e7c5ebf9bc657b0ff700304e5a6502796','battery-states-xjtu.elf':'eef444910b05e0a19cd2b4d152c64adfcad14e5133826ff0f02135396f513b23','battery-states-kit.elf':'5977f468bfd8f052c849b56b1892ca0752a5f0ced718267bf5f25843ba3c55fb','battery-asm.elf':None}
    out={}
    for name,expected in targets.items():
        dst=W/name
        if not dst.exists() or (expected and sha(dst)!=expected):
            shutil.copyfile(OLD/name,dst)
        actual=sha(dst)
        if expected and actual!=expected: raise ValueError((name,actual,expected))
        if name.endswith('.elf'): dst.chmod(0o755)
        out[name]=actual
    checkout = Path(os.environ['BATTERY_REPO'])
    original = W / 'original'
    original.mkdir(exist_ok=True)
    numerical_sources = {
        'xjtu_capacity_models.py': '305923c0b40b96950de552de42948e53c6085125a004627335a0f25149a91511',
        'xjtu_qwen_capacity.py': '763eea3ee363426d0f3a79ba42cbb0d1f2de2c0d77366ef26e74600a01d01746',
        'kit_capacity_experiment.py': '7856f996544778000111a0633469d63d0d12ffbd04c9442ca46fb6e9785fa4f4',
        'deployment.py': '795794dfa13957072bc5d8be6bcb1624b9555f228d8dc0bd71677660ff2639c9',
        'xjtu_causal_features.py': '004143c0c4e63dbb304cc60c3d6058b8d01b67c55cd52cff4f89dd2b89ab20e1',
        'xjtu_locked_test.py': '8014b59829e6afc53d3e01b9b3539348900449c398d37ade0117c70160572a56',
        'adapt.py': '36aa8197d49d46fe53acf31bef8141bf1ed8bcbfeb26aecc4d387a38c9c20fd8',
    }
    for name, expected in numerical_sources.items():
        path = checkout / 'colab_sources/assembly' / name
        if sha(path) != expected:
            raise ValueError(f'Numerical source fingerprint mismatch: {name}')
        shutil.copyfile(path, original / name)
        out['original/'+name] = expected
    save(O/'fixed_models.json',out)
def source():
    if not (R/'.git').exists():
        run(['git','init','-q',R]); run(['git','-C',R,'remote','add','origin','https://github.com/ggml-org/llama.cpp.git'])
    explicit='074f1f3f730c1d17f34645d62c1859c74bedbdd8'
    lock=O/'source_lock.json'
    target=json.loads(lock.read_text())['commit'] if lock.exists() else explicit
    if not (R/'include/llama.h').exists():
        try:run(['git','-C',R,'fetch','--quiet','--depth','1','origin',target])
        except subprocess.CalledProcessError:
            if lock.exists():raise
            run(['git','-C',R,'fetch','--quiet','--depth','1','origin','HEAD'])
        run(['git','-C',R,'checkout','--quiet','--detach','FETCH_HEAD'])
    revision=capture(['git','-C',R,'rev-parse','HEAD'])
    if lock.exists():assert revision==target
    save(lock,dict(commit=revision,url='https://github.com/ggml-org/llama.cpp',requested=explicit))
    with zipfile.ZipFile(O/'llama_interfaces.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in [R/'include/llama.h',R/'src/models/qwen3.cpp',R/'src/llama-graph.cpp',R/'src/llama-model.cpp',R/'ggml/include/ggml.h',R/'ggml/include/ggml-backend.h',R/'gguf-py/gguf/gguf_writer.py',R/'gguf-py/gguf/constants.py']:
            if p.exists():z.write(p,p.name)
    args=['cmake','-S',R,'-B',W/'build','-DCMAKE_BUILD_TYPE=Release','-DBUILD_SHARED_LIBS=ON','-DGGML_NATIVE=ON','-DGGML_CUDA=OFF','-DLLAMA_CURL=OFF','-DLLAMA_OPENSSL=OFF','-DLLAMA_BUILD_TESTS=OFF','-DLLAMA_BUILD_TOOLS=OFF','-DLLAMA_BUILD_SERVER=OFF','-DLLAMA_BUILD_EXAMPLES=OFF','-DLLAMA_BUILD_COMMON=OFF']
    run(args);run(['cmake','--build',W/'build','--target','llama','-j',str(min(6,len(os.sched_getaffinity(0))))])
    save(O/'build_complete.json',dict(commit=revision,libraries=[p.name for p in (W/'build/bin').glob('*.so*')]))
def main():
    W.mkdir(exist_ok=True);O.mkdir(exist_ok=True)
    hw=dict(cpu=capture(['lscpu']),machine=platform.machine(),affinity=sorted(os.sched_getaffinity(0)),cpu_max=(Path('/sys/fs/cgroup/cpu.max').read_text().strip() if Path('/sys/fs/cgroup/cpu.max').exists() else None),mem=Path('/proc/meminfo').read_text().splitlines()[0],rapl=[str(p) for p in Path('/sys/devices/virtual/powercap').rglob('energy_uj') if os.access(p,os.R_OK)],gpu=capture(['nvidia-smi','--query-gpu=name,memory.total','--format=csv,noheader']) if shutil.which('nvidia-smi') else None,compiler=capture(['g++','-dumpfullversion']),utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    save(O/'hardware.json',hw)
    with concurrent.futures.ThreadPoolExecutor(2) as e:
        futures=[e.submit(f) for f in [source,files]]
        for f in concurrent.futures.as_completed(futures): f.result()
    save(O/'bootstrap_complete.json',{'sha':sha(O/'source_lock.json')})
if __name__=='__main__':main()
