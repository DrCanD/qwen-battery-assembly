"""Prepare unchanged features and qualify both unmodified llama.cpp embedding paths on development cells."""
from bootstrap import W,O,OLD,R,sha,save,run
from pathlib import Path
from types import SimpleNamespace
import ast, json, os, shutil, subprocess, sys, time
import numpy as np
import pandas as pd
LIB=W/'build/bin'
BIN=W/'battery-llama'
MODEL=W/'battery-qwen-q8.gguf'
ASML=W/'qwen_q8.asmbin'
DSETS=('KIT','XJTU')
def snippets(file,names,**kwargs):
    src=W/'original'/file
    node=ast.parse(src.read_text())
    node.body=[n for n in node.body if isinstance(n,ast.FunctionDef) and n.name in names]
    assert {n.name for n in node.body}==set(names)
    env=dict(np=np,pd=pd,Path=Path,json=json,**kwargs)
    exec(compile(node,str(src),'exec'),env)
    return SimpleNamespace(**{k:env[k] for k in names})
def tables(split):
    xroot=O.parent/'XJTU_iki_hedef_bir_puan_v1'
    kroot=O.parent/'KIT_WLTP_iki_hedef_v1'
    read=lambda p:json.loads(p.read_text())
    cm=snippets('xjtu_capacity_models.py',['table','metrics'],GOAL=xroot,digest=sha,readj=read)
    kt=snippets('kit_capacity_experiment.py',['table'],ROOT=kroot,wave=SimpleNamespace(js=read,digest=sha))
    q=snippets('xjtu_qwen_capacity.py',['groups','units','numeric_groups'])
    wire=snippets('deployment.py',['wire'],qm=q).wire
    rows={}
    for ds in DSETS:
        if ds=='KIT':d=kt.table(split)
        elif split=='dev':d=cm.table(split,[sorted(read(xroot/'features_dev/audit.json')['cells'])[0]])
        else:d=cm.table(split)
        if split=='dev':d=d.iloc[np.linspace(0,len(d)-1,4,dtype=int)]
        rows[ds]=(d.reset_index(drop=True),wire(d))
    return rows,cm
def compile_adapter():
    inc=['-I'+str(R/'include'),'-I'+str(R/'ggml/include')]
    run(['g++','-O3','-march=native','-std=c++17',*inc,W/'battery_llama.cpp','-L'+str(LIB),'-Wl,-rpath,'+str(LIB),'-lllama','-lggml','-lggml-base','-o',BIN])
def args(ds,engine,n=1):
    if engine=='NASM':return [str(W/('battery-states-'+ds.lower()+'.elf')),str(ASML)]
    return [str(BIN),str(MODEL),str(W/(ds+'.head')),str(n),engine]
def single(cmd,x,dim,dt):
    p=subprocess.run(list(map(str,cmd)),input=np.ascontiguousarray(x,dtype='<f4').tobytes(),capture_output=True,timeout=360)
    if p.returncode:raise RuntimeError(str(cmd[0])+' : '+str(p.returncode)+' '+p.stderr.decode(errors='replace')[-4200:])
    a=np.frombuffer(p.stdout,dtype=dt).reshape(-1,dim)
    assert np.isfinite(a).all()
    return a
def prepare():
    for x in ['fixed_models.json','source_lock.json']:
        while not (O/x).exists():time.sleep(4)
    if not (MODEL.exists() and (O/'gguf_audit.json').exists() and all((W/(d+'.head')).exists() for d in DSETS)):
        run([sys.executable,W/'convert.py'])
    while not (O/'build_complete.json').exists():
        print('Waiting for llama.cpp shared library',flush=True);time.sleep(25)
    compile_adapter()
    dev,_=tables('dev');observations=[]; modes={}
    for ds,(d,xs) in dev.items():
        locked=(OLD/(ds+'_example.f32')).read_bytes()
        diff=float(np.max(np.abs(xs[0]-np.frombuffer(locked,'<f4'))))
        assert diff<1.e-5 and np.isfinite(xs).all() and xs.shape==(4,215)
        xs.tofile(W/(ds+'_development.f32'))
        native=single(args(ds,'NASM'),xs,2,'<f8')
        expected=json.loads((OLD/(ds+'_example.json')).read_text())['output']
        assert np.max(np.abs(native[0]-expected))<1.e-11
        tokens=single(args(ds,'embeds'),xs[:1],8*1024,'<f4').reshape(3,8,1024)
        asm=single([W/'battery-asm.elf',ASML,'1'],tokens,9*1024,'<f4').reshape(3,9,1024)
        for mode,sm in [('pool','states'),('stock','stock-states')]:
            try:
                states=single(args(ds,sm),tokens,9*1024,'<f4').reshape(3,9,1024)
                cos=np.sum(states*asm,axis=2)/(np.linalg.norm(states,axis=2)*np.linalg.norm(asm,axis=2))
                pred=single(args(ds,mode),xs,2,'<f8')
                observations.append(dict(dataset=ds,mode=mode,cosine_min=float(cos.min()),cosine_mean=float(cos.mean()),cosine_mid=float(cos[:,-1].min()),mae_soc_delta_pp=float(np.abs(native-pred).mean(0)[0]*100),mae_soh_delta_pp=float(np.abs(native-pred).mean(0)[1]*100),max_abs_state_pp=float(np.abs(native-pred).max()*100),wire_delta=diff))
                modes[(ds,mode)]=bool(cos.min()>.85 and np.isfinite(pred).all())
                print('DEV',observations[-1],flush=True)
            except Exception as e:
                print('DEV route error',ds,mode,str(e),flush=True);modes[ds,mode]=False
        pd.DataFrame(observations).to_csv(O/'development_checks.csv',index=False)
    mode=next((m for m in ['pool','stock'] if all(modes[d,m] for d in DSETS)),None)
    if not mode:raise ValueError('No llama.cpp route passed development-state integrity; see log')
    save(O/'method_lock.json',dict(llama_mode=mode,gguf=sha(MODEL),exe=sha(BIN),source=sha(W/'battery_llama.cpp'),heads={d:sha(W/(d+'.head')) for d in DSETS},predefined='prefer embedding-only pooling with all unpooled final vectors; otherwise standard embedding API; minimum cosine >0.85 on dev, no target refit',available_modes={m:all(modes[d,m] for d in DSETS) for m in ['pool','stock']},panel='all locked XJTU and KIT records; equal weight to physical cells; 1.0 pp threshold on SoC and SoH MAE',thread1=min(os.sched_getaffinity(0)),nthread2=min(2,len(os.sched_getaffinity(0))),ci='paired physical-cell bootstrap, 10000, seed 20261130; descriptive',test_repeats='frozen NASM per-record predictions are checked by fresh device runs'))
if __name__=='__main__':prepare()
