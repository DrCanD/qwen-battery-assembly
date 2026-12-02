"""Cross-build the same application and Qwen runtime for AArch64 and exercise it under QEMU."""
from qualify import *
import hashlib, json, subprocess, shutil, tarfile, tempfile
def arm():
    apt=['apt-get','-o','Acquire::Retries=3','-o','Acquire::http::Timeout=40']
    if not all(shutil.which(x) for x in ['aarch64-linux-gnu-g++','qemu-aarch64']):
        run([*apt,'-qq','update']);run([*apt,'-qq','install','-y','--no-install-recommends','g++-aarch64-linux-gnu','qemu-user'])
    cc='aarch64-linux-gnu-g++';b=W/'arm-build';pkg=W/'arm-distribution';lib=pkg/'lib'
    lib.mkdir(exist_ok=True,parents=True);env=dict(os.environ,LC_ALL='C')
    cfg=['cmake','-S',R,'-B',b,'-DCMAKE_SYSTEM_NAME=Linux','-DCMAKE_SYSTEM_PROCESSOR=aarch64','-DCMAKE_C_COMPILER=aarch64-linux-gnu-gcc','-DCMAKE_CXX_COMPILER='+cc,'-DCMAKE_BUILD_TYPE=Release','-DBUILD_SHARED_LIBS=ON','-DGGML_NATIVE=OFF','-DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod','-DCMAKE_C_FLAGS=-mcpu=cortex-a76','-DCMAKE_CXX_FLAGS=-mcpu=cortex-a76','-DGGML_CPU_KLEIDIAI=OFF','-DGGML_OPENMP=OFF','-DGGML_CUDA=OFF','-DLLAMA_CURL=OFF','-DLLAMA_OPENSSL=OFF','-DLLAMA_BUILD_TESTS=OFF','-DLLAMA_BUILD_TOOLS=OFF','-DLLAMA_BUILD_SERVER=OFF','-DLLAMA_BUILD_EXAMPLES=OFF','-DLLAMA_BUILD_COMMON=OFF']
    run(cfg,env=env);run(['cmake','--build',b,'--target','llama','-j',str(min(2,len(os.sched_getaffinity(0))))],env=env)
    exe=pkg/'battery-llama';run([cc,'-O3','-mcpu=cortex-a76','-std=c++17','-I'+str(R/'include'),'-I'+str(R/'ggml/include'),W/'battery_llama.cpp','-L'+str(b/'bin'),'-Wl,-rpath,$ORIGIN/lib','-Wl,-rpath-link,'+str(b/'bin'),'-lllama','-lggml','-lggml-base','-o',exe])
    for p in (b/'bin').glob('*.so*'):
        q=lib/p.name
        if q.exists() or q.is_symlink():continue
        if p.is_symlink():q.symlink_to(os.readlink(p))
        else:shutil.copyfile(p,q)
    cfg=json.loads((O/'method_lock.json').read_text());mode=cfg['llama_mode']
    dev,_=tables('dev');rows=[]
    for ds,(d,x) in dev.items():
        shutil.copyfile(W/(ds+'.head'),pkg/(ds+'.head'))
        x.tofile(pkg/(ds+'_four.f32'))
        seq=['qemu-aarch64','-cpu','max','-L','/usr/aarch64-linux-gnu','-E','LD_LIBRARY_PATH='+str(lib),str(exe),str(MODEL),str(pkg/(ds+'.head')),'1',mode]
        p=subprocess.run(seq,input=x.tobytes(),capture_output=True,timeout=1800)
        if p.returncode:raise RuntimeError('ARM: '+p.stderr.decode(errors='replace')[-2400:])
        arm=np.frombuffer(p.stdout,'<f8').reshape(len(d),2)
        host=single(args(ds,mode),x,2,'<f8');asm=single(args(ds,'NASM'),x,2,'<f8')
        assert np.isfinite(arm).all() and np.all((arm[:,0]>=0)&(arm[:,0]<=1))
        pd.DataFrame({'record':d.record,'x86_soc':host[:,0],'x86_soh':host[:,1],'aarch64_soc':arm[:,0],'aarch64_soh':arm[:,1]}).to_csv(pkg/(ds+'_reference.csv'),index=False)
        for i,row in d.iterrows():rows.append(dict(dataset=ds,record=row.record,arm_soc=arm[i,0],arm_soh=arm[i,1],x86_soc=host[i,0],x86_soh=host[i,1],nasm_soc=asm[i,0],nasm_soh=asm[i,1]))
        print('ARM_FUNCTIONAL',ds,'rows',len(d),'max delta pp',100*np.max(np.abs(arm-host),axis=0),flush=True)
    pd.DataFrame(rows).to_csv(O/'arm_functional.csv',index=False)
    elf=subprocess.check_output(['readelf','-h',exe],text=True)
    assert 'AArch64' in elf
    meta=dict(native_hardware_measurement=False,execution='qemu-aarch64 -cpu max user-mode on Colab Intel x86_64',target='Linux AArch64, Cortex-A76, ARMv8.2-A dotprod',compiler=subprocess.check_output([cc,'--version'],text=True).splitlines()[0],qemu=subprocess.check_output(['qemu-aarch64','--version'],text=True).splitlines()[0],source_revision=json.loads((O/'source_lock.json').read_text())['commit'],gguf=sha(MODEL),head={ds:sha(pkg/(ds+'.head')) for ds in DSETS},binary=sha(exe),rows=len(rows),elf_header=elf)
    save(pkg/'manifest.json',meta)
    (pkg/'run-example.sh').write_text('#!/bin/sh\nset -eu\nbase=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)\ncd "$base"\ncase "${1:-KIT}" in KIT|XJTU) ds=${1:-KIT};; *) echo "KIT or XJTU expected" >&2; exit 2;; esac\nexport LD_LIBRARY_PATH="$base/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"\nexec ./battery-llama battery-qwen-q8.gguf "$ds.head" "${2:-1}" '+mode+' < "$ds'+'_four.f32"\n'.replace('$ds_four','${ds}_four'))
    # Keep the data name separate from the variable in POSIX shells.
    p=pkg/'run-example.sh';p.write_text(p.read_text().replace('"$ds_four.f32"','"${ds}_four.f32"').replace('\\$\x7b','$\x7b'));p.chmod(0o755)
    (pkg/'README.txt').write_text('Linux ARM64 / Cortex-A76 with dot-product. The package contains 310 validated Qwen tensors in battery-qwen-q8.gguf, the public llama.cpp libraries, application and two fixed readouts. Unpack it on the board. Run: ./run-example.sh KIT > estimate.f64. Each input record contains 215 little-endian float32 values; each output pair is SoC then SoH as little-endian float64 fractions. Four development records and the x86/ARM reference outputs are supplied per dataset. ARM results here were observed with QEMU on Colab; board latency and power need separate measurement.\n')
    pack=W/'ARM64_Qwen_Batarya.tar'
    with tarfile.open(pack,'w') as tar:
        tar.add(pkg,arcname='ARM64_Qwen_Batarya');tar.add(MODEL,arcname='ARM64_Qwen_Batarya/battery-qwen-q8.gguf')
        tar.add(R/'LICENSE',arcname='ARM64_Qwen_Batarya/LLAMA_CPP_LICENSE.txt')
    target=O/pack.name
    if not target.exists():shutil.copyfile(pack,target.with_suffix('.part'));target.with_suffix('.part').replace(target)
    meta['archive_sha']=sha(pack);meta['archive_bytes']=pack.stat().st_size;assert meta['archive_sha']==sha(target)
    save(O/'arm_complete.json',meta)
if __name__=='__main__':arm()
