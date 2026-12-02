"""Linux static NASM deployment from normalized telemetry groups to both states."""
import hashlib, io, json, os, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits
sys.path.insert(0,'/content/battery_asm_v1/experiment')
from experiment import OUT, WORK, WEIGHTS, Inputs, Native, frame, model_head, development_samples, forecast, cm, qm, NOM, savej
from adapt import frozen_test
HERE=Path(__file__).resolve().parent
def pack(name,heads,inp,folder):
    folder.mkdir(exist_ok=True,parents=True);blob=io.BytesIO();lines=['section .rodata align=64']
    def data(label,x,dtype):
        a=np.ascontiguousarray(x,dtype=dtype)
        if a.size==0:a=np.zeros(1,dtype=dtype)
        offset=blob.tell();blob.write(a.tobytes())
        lines.extend(['align 32',label+': incbin "deployment.bin",'+str(offset)+','+str(a.nbytes)])
    dims=[2*len(c) for c in inp.fields.values()]
    lines.append('%define N_INPUT '+str(sum(dims)))
    data('token_bank',inp.tokens,'<f4');data('input_dims',dims,'<u4')
    ptr={a:[] for a in ['proj','read','mu','sd','lin','centers','coef']}
    bias=[];gam=[];counts=[]
    def add(group,label,x,dtype):
        data(label,x,dtype);ptr[group].append(label)
    for k,(pr,rd) in enumerate(inp.params):
        for j,p in enumerate(pr):add('proj',f'p_{k}_{j}',p,'<f4')
        for j,p in enumerate(rd):add('read',f'r_{k}_{j}',p,'<f4')
        m=heads[k]
        if len(m)==5:
            mu,sd,phi,lin,reg=m
            co=.008*(phi.normalization_.astype(float).T@reg.coef_.astype(float).reshape(-1))
            gamma=float(phi.gamma);centers=phi.components_
            lincoef=.002*np.asarray(lin.coef_).reshape(-1)
            off=.002*float(lin.intercept_)+.008*float(reg.intercept_)
        else:
            mu,sd,reg=m;centers=np.empty((0,432));co=np.empty(0);gamma=0.
            lincoef=reg.coef_.reshape(-1);off=float(reg.intercept_)
        for key,x in [('mu',mu),('sd',sd),('lin',lincoef),('centers',centers),('coef',co)]:add(key,key+'_'+str(k),x,'<f8')
        counts.append(len(co));gam.append(-gamma);bias.append(off)
    data('bias_vals',bias,'<f8');data('minus_gamma',gam,'<f8');data('counts',counts,'<u4');data('nominal_ah',[NOM[name]],'<f8')
    for key,v in ptr.items():lines.extend(['align 8',key+'_ptr: dq '+','.join(v)])
    (folder/'deployment.inc').write_text('\n'.join(lines)+'\n');(folder/'deployment.bin').write_bytes(blob.getvalue())
    obj=folder/'estimator.o'
    subprocess.run(['nasm','-f','elf64','-DFAST_Q8=1','-I'+str(WORK/'llm.asm/shared')+'/','-I'+str(folder)+'/',HERE/'estimator.asm','-o',obj],cwd=folder,check=True)
    shared=WORK/'battery_build';binary=folder/('battery-states-'+name.lower())
    subprocess.run(['ld','--gc-sections','-s','-z','noexecstack','-z','noseparate-code',*[shared/(s+'.o') for s in ['syscalls','math','matmul','threads','tokenizer','transformer']],obj,'-o',binary],check=True)
    headers=subprocess.check_output(['readelf','-l',binary],text=True)
    assert 'INTERP' not in headers
    return binary
def wire(d):
    xs=qm.numeric_groups(d,qm.groups())
    return np.column_stack([*xs,d.draw_ah.to_numpy()]).astype('<f4')
def decode(exe,inputs,hidden=False):
    cmd=[str(exe),str(WEIGHTS)]+(['--hidden'] if hidden else [])
    r=subprocess.run(cmd,input=np.ascontiguousarray(inputs,dtype='<f4').tobytes(),capture_output=True,check=True)
    return np.frombuffer(r.stdout,dtype='<f8').reshape(len(inputs),2)
class Service:
    def __init__(self,exe):
        self.p=subprocess.Popen([str(exe),str(WEIGHTS)],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    def infer(self,v):
        self.p.stdin.write(v.tobytes());self.p.stdin.flush();b=self.p.stdout.read(16)
        if len(b)!=16:raise RuntimeError(f'Static service exited: {self.p.poll()}')
        return np.frombuffer(b,dtype='<f8').copy()
    def rss(self):
        return int(next(x.split()[1] for x in Path(f'/proc/{self.p.pid}/status').read_text().splitlines() if x.startswith('VmHWM:')))/1024
    def close(self):
        self.p.stdin.close();assert self.p.wait(timeout=10)==0
def smoke(inp):
    name,dev=development_samples()[0];dev=dev.iloc[:1]
    m=model_head(name);exe=pack(name,m[0],inp,WORK/'smoke_pack');native=Native(WORK/'battery_build/battery-asm',1)
    g=qm.numeric_groups(dev,inp.fields)
    z=np.stack([inp.project(native.forward(inp.from_groups(g,k)[0]),k) for k in range(3)])[:,None]
    native.close()
    ref=forecast(name,m,dev,z)['Qwen'][0];f=decode(exe,wire(dev))
    head=decode(exe,np.column_stack((z[:,0,:].reshape(1,-1),dev.draw_ah.to_numpy())),True)
    res={'reference_soh':float(ref),'standalone_soh':float(f[0,1]),'head_only_soh':float(head[0,1]),
         'head_difference_pp':float(abs(head[0,1]-ref)*100),'end_to_end_difference_pp':float(abs(f[0,1]-ref)*100)}
    savej(OUT/'standalone_smoke.json',res);print('STANDALONE_DEV',res,flush=True)
    assert res['head_difference_pp']<.01 and res['end_to_end_difference_pp']<1.,'Readout integrity check (development data)'
def main():
    inp=Inputs();smoke(inp)
    while not all((OUT/f).is_file() for f in ['adapt_complete.json','paired_cpu_summary.csv']):time.sleep(10)
    outrows=[];allcells=[];latency=[];sensitivity=[]
    for dataset in ['KIT','XJTU']:
        folder=WORK/('deploy_'+dataset);m=joblib.load(OUT/(dataset+'_matched_readouts.joblib'))['NASM_Q8']
        exe=pack(dataset,m['models'],inp,folder);dest=OUT/(exe.name+'.elf');shutil.copyfile(exe,dest)
        exe_sha=cm.digest(exe);d=frame(dataset,'test');z=frozen_test(dataset,d)
        hwire=np.column_stack([z.transpose(1,0,2).reshape(len(d),-1),d.draw_ah.to_numpy()]).astype('<f4')
        old=pd.read_csv(OUT/(dataset+'_matched_readout_predictions.csv.gz')).set_index('record').loc[d.record]
        ref=old[['NASM_Q8_retrained_Qwen_soc','NASM_Q8_retrained_Qwen_soh']].to_numpy()
        head=decode(exe,hwire,True);max_head=float(np.max(np.abs(head-ref))*100)
        assert max_head<.01
        service=Service(exe);xs=wire(d);gold=[];direc=OUT/('standalone_checkpoints_'+dataset);direc.mkdir(exist_ok=True)
        # Warm the file-backed model before any timing observation.
        service.infer(xs[0])
        for i in range(0,len(d),24):
            ids=d.record.iloc[i:i+24].to_numpy(dtype=str);p=direc/f'{i:05d}.npz'
            if p.exists():
                with np.load(p,allow_pickle=False) as a:
                    assert np.array_equal(ids,a['record']) and str(a['elf'])==exe_sha
                    pair,tm=a['pred'],a['ms']
            else:
                pair=[];tm=[]
                for x in xs[i:i+24]:
                    ts=time.perf_counter_ns();pair.append(service.infer(x));tm.append((time.perf_counter_ns()-ts)/1e6)
                pair=np.array(pair);tm=np.array(tm)
                with p.with_suffix('.partial').open('wb') as f:np.savez_compressed(f,record=ids,pred=pair,ms=tm,elf=exe_sha)
                p.with_suffix('.partial').replace(p)
            assert np.isfinite(pair).all();gold.append(pair)
            latency.extend(dict(dataset=dataset,record=r,ms=float(ms)) for r,ms in zip(ids,tm))
            savej(OUT/'standalone_progress.json',dict(dataset=dataset,done=min(i+24,len(d)),total=len(d)))
            print('STANDALONE_PANEL',dataset,min(i+24,len(d)),len(d),flush=True)
        rss=service.rss();service.close();gold=np.concatenate(gold)
        a,c=cm.metrics(d,gold[:,0],gold[:,1]);allcells.append(c.assign(dataset=dataset))
        difference=np.abs(gold-ref)*100
        outrows.append(dict(dataset=dataset,head=m['head'],**a,maximum_head_only_delta_pp=max_head,
            median_full_soh_difference_pp=float(np.median(difference[:,1])),p95_full_soh_difference_pp=float(np.quantile(difference[:,1],.95)),
            max_full_soh_difference_pp=float(difference[:,1].max()),elf_bytes=dest.stat().st_size,elf_sha256=exe_sha,native_peak_rss_MiB=rss))
        frameout=d[['cell','record','y_soc','y_soh','draw_ah']].copy()
        frameout['soc']=gold[:,0];frameout['soh']=gold[:,1];frameout['bridge_soc']=ref[:,0];frameout['bridge_soh']=ref[:,1]
        frameout.to_csv(OUT/(dataset+'_standalone_predictions.csv.gz'),index=False)
        pd.DataFrame(outrows).to_csv(OUT/'standalone_scores.csv',index=False)
        pd.DataFrame(latency).to_csv(OUT/'standalone_latency.csv.gz',index=False)
        pd.concat(allcells).to_csv(OUT/'standalone_cells.csv',index=False)
    # The executable's circulating state update uses the same initial-condition and integrator contract.
    savej(OUT/'standalone_complete.json',dict(scores=cm.digest(OUT/'standalone_scores.csv'),cells=cm.digest(OUT/'standalone_cells.csv'),
      pure_transformer_and_readout='ELF64 static Linux, no interpreter or libc: input is normalized pre-300 s telemetry groups plus drawn Ah; output is SoC and SoH',
      records=sum(int(x['n']) for x in outrows)))
if __name__=='__main__':
    with threadpool_limits(1):main()
