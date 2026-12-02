"""Numerical interface, paired frozen-panel tests, clinical-free battery metrics."""
from pathlib import Path
import hashlib, json, os, shutil, subprocess, sys, time, warnings
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits
import xjtu_capacity_models as cm
import xjtu_qwen_capacity as qm
import kit_capacity_experiment as kit
from build_native import build, HERE, WORK, OUT, COMMIT
WEIGHTS=WORK/'qwen_q8.asmbin'
NOM={'XJTU':2.,'KIT':3.}
def savej(p,obj):
    tmp=p.with_suffix(p.suffix+'.partial');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False));tmp.replace(p)
def frame(name,split):
    d=cm.table(split) if name=='XJTU' else kit.table(split)
    assert not d.record.duplicated().any()
    return d.reset_index(drop=True)
def cached(name,split,d):
    if name=='XJTU':
        for cell in d.cell.unique():
            p=cm.GOAL/f'qwen_{split}'/(cell+'.npz')
            assert cm.digest(p)==cm.readj(p.with_suffix('.json'))['sha']
        return qm.assembled(split,d)
    root=kit.ROOT;path=root/f'qwen_{split}.npz'
    assert cm.digest(path)==cm.readj(root/f'encoded_{split}.json')['sha']
    with np.load(path,allow_pickle=False) as f:
        idx=pd.Index(f['record']).get_indexer(d.record)
        assert np.all(idx>=0)
        return f['h'][:,idx,:]
def model_head(name):
    if name=='XJTU':
        lock=cm.readj(cm.GOAL/'model_lock.json')
        assert cm.digest(cm.GOAL/'capacity_models.joblib')==lock['sha']['physical_weights']
        assert cm.digest(cm.GOAL/'qwen_readouts.joblib')==lock['sha']['qwen_weights']
        m=joblib.load(cm.GOAL/'capacity_models.joblib')
        return joblib.load(cm.GOAL/'qwen_readouts.joblib'),{'kernel':m['kernel'],'prep':m['prep']}
    lock=cm.readj(kit.ROOT/'model_lock.json')
    assert cm.digest(kit.ROOT/'kit_weights.joblib')==lock['weights_sha256']
    m=joblib.load(kit.ROOT/'kit_weights.joblib')
    return m['readouts'],{'wide_partial_ridge0.01':m['physics']['wide_partial_ridge0.01']}
def forecast(name,model,d,z):
    heads,phys=model
    q=np.mean([qm.predict_readout(m,z[k]) for k,m in enumerate(heads)],axis=0)
    if name=='XJTU':p=cm.predict_models(phys,d)['kernel'];w=.5
    else:p=kit.predict_physical(phys,d)['wide_partial_ridge0.01'];w=.25
    return {'Qwen':q,'hybrid':w*q+(1-w)*p,'physical':p}
def soctype(name,d,h):
    return np.clip(1.-d.draw_ah.to_numpy()/(NOM[name]*np.clip(h,.1,1.4)),0.,1.)
class Inputs:
    def __init__(self):
        import torch
        from transformers import AutoTokenizer
        from safetensors import safe_open
        self.fields=qm.groups()
        hf=Path((WORK/'hf_path.txt').read_text())
        tok=AutoTokenizer.from_pretrained(hf,local_files_only=True)
        ids=[tok.encode(k,add_special_tokens=False)[-1] for k in [*self.fields,'capacity']]
        with safe_open(hf/'model.safetensors',framework='pt',device='cpu') as f:
            table=f.get_slice('model.embed_tokens.weight')
            self.tokens=np.stack([table[i:i+1,:][0].half().float().numpy() for i in ids])
        self.params=[]
        for seed in qm.SEEDS:
            rng=np.random.default_rng(seed)
            def mat(n,m,s):
                return (rng.standard_normal((n,m),dtype=np.float32)*(s/np.sqrt(n))).astype(np.float32)
            self.params.append(([mat(2*len(v),1024,.035) for v in self.fields.values()],[mat(1024,144,1.) for _ in range(3)]))
    def input(self,d,k):
        data=qm.numeric_groups(d,self.fields)
        return self.from_groups(data,k)
    def from_groups(self,data,k):
        p,_=self.params[k]
        x=[self.tokens[j]+a@m for j,(a,m) in enumerate(zip(data,p))]
        x.append(np.broadcast_to(self.tokens[-1],(len(x[0]),1024)))
        return np.stack(x,axis=1).astype(np.float16).astype('<f4')
    def project(self,h,k):
        if not np.isfinite(h).all():raise ValueError('nonfinite native states')
        v=[h[7],h[:7].mean(axis=0),h[8]]
        out=[]
        for a,m in zip(v,self.params[k][1]):
            center=a-a.mean()
            out.append((center/np.sqrt(np.mean(center*center)+1.e-5))@m)
        return np.concatenate(out)
class Native:
    def __init__(self,exe,threads):
        self.exe=exe
        self.p=subprocess.Popen([str(exe),str(WEIGHTS),str(threads)],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    def forward(self,x):
        self.p.stdin.write(np.ascontiguousarray(x,dtype='<f4').tobytes());self.p.stdin.flush()
        b=self.p.stdout.read(9*1024*4)
        if len(b)!=9*1024*4: raise RuntimeError(f'{self.exe} output ended: {self.p.poll()}')
        return np.frombuffer(b,dtype='<f4').reshape(9,1024)
    def rss(self):
        return int(next(line.split()[1] for line in Path(f'/proc/{self.p.pid}/status').read_text().splitlines() if line.startswith('VmHWM:')))/1024
    def close(self):
        self.p.stdin.close()
        assert self.p.wait(timeout=20)==0
def development_samples():
    ids=cm.readj(cm.GOAL/'features_dev/audit.json')['cells']
    d=cm.table('dev',[sorted(ids)[0]])
    k=kit.table('dev')
    return [(n,p.iloc[np.linspace(0,len(p)-1,4,dtype=int)].reset_index(drop=True)) for n,p in [('XJTU',d),('KIT',k)]]
def bench(exe,inp,dev,threads,heads=None):
    native=Native(exe,threads);times=[];reps=[];dig=[]
    for name,rows in dev:
        for i in range(len(rows)):
            row=rows.iloc[i:i+1];zs=[]
            start=time.perf_counter();data=qm.numeric_groups(row,inp.fields)
            enc=0.
            for k in range(3):
                x=inp.from_groups(data,k)[0];t=time.perf_counter()
                states=native.forward(x);enc+=time.perf_counter()-t
                zs.append(inp.project(states,k))
            z=np.stack(zs)[:,None]
            if heads is not None:
                allh=forecast(name,heads[name],row,z);soctype(name,row,allh['hybrid'])
            end=time.perf_counter()
            if i>0 or name!='XJTU':
                times.append([enc*1000,(end-start)*1000])
            reps.append(z)
    rss=native.rss();native.close()
    t=np.array(times)
    return dict(engine=Path(exe).name,threads=threads,n_timed=len(t),n_warmup=1,peak_native_RSS_MiB=rss,
        encoder_p50_ms=float(np.median(t[:,0])),encoder_p95_ms=float(np.quantile(t[:,0],.95)),
        pipeline_p50_ms=float(np.median(t[:,1])),pipeline_p95_ms=float(np.quantile(t[:,1],.95))),np.concatenate(reps,axis=1)
def locked_native():
    exe=build();shutil.copyfile(exe,OUT/'battery-asm.elf')
    inp=Inputs();dev=development_samples();heads={n:model_head(n) for n in NOM}
    refs=np.concatenate([cached(n,'dev',v) for n,v in dev],axis=1)
    benchrows=[];devout=None
    for nt in sorted({1,min(2,len(os.sched_getaffinity(0)))}):
        timings,devout=bench(exe,inp,dev,nt,heads);benchrows.append(timings)
        print('DEV_NATIVE',nt,timings,flush=True)
    cos=np.sum(devout*refs,axis=2)/(np.linalg.norm(devout,axis=2)*np.linalg.norm(refs,axis=2))
    print('DEV_COS',float(cos.min()),float(np.median(cos)),flush=True)
    assert np.isfinite(cos).all() and np.median(cos)>.85, 'Transformer state probe failed; inspect development only.'
    nt=min(benchrows,key=lambda b:b['encoder_p50_ms'])['threads']
    lock={'commit':COMMIT,'elf_sha256':cm.digest(exe),'weights':cm.readj(OUT/'setup_complete.json')['weights_sha256'],
          'project':cm.digest(HERE/'experiment.py'),'input_scaling':cm.digest(qm.__file__),'threads':nt,
          'development_cosine_min':float(cos.min()),'development_cosine_median':float(np.median(cos)),
          'frozen_targets':{'XJTU':'qwen_kernel','KIT':'Q25_wide_partial_ridge0.01'},
          'metric':'physical cell macro MAE, percentage points; strict 1 pp both; equivalence delta margin = +/-0.1 pp',
          'test':'previously evaluated named physical-cell panel, retrospective replay; no refit'}
    stored=OUT/'native_lock.json'
    if stored.is_file():
        old=cm.readj(stored)
        for key in ['commit','elf_sha256','weights','project','input_scaling','frozen_targets']: assert old[key]==lock[key]
        nt=old['threads'];lock=old
    else:savej(stored,lock)
    pd.DataFrame(benchrows).to_csv(OUT/'runtime_summary.csv',index=False)
    np.savez(WORK/'dev_native.npz',z=devout,reference=refs)
    rows=[];details=[];conf=[];native=Native(exe,nt)
    for name in ['KIT','XJTU']:
        d=frame(name,'test')
        cached_z=cached(name,'test',d)
        original=forecast(name,heads[name],d,cached_z)
        oldroot=kit.ROOT if name=='KIT' else cm.GOAL
        old=pd.read_csv(oldroot/'test_predictions.csv.gz').set_index('record').loc[d.record]
        prefix='Q25_wide_partial_ridge0.01_soh' if name=='KIT' else 'pred_soh_qwen_kernel'
        assert np.max(np.abs(old[prefix].to_numpy()-original['hybrid']))<1e-5
        outdir=OUT/('checkpoints_'+name);outdir.mkdir(exist_ok=True)
        chunks=[];key=hashlib.sha256(json.dumps([lock['elf_sha256'],lock['weights'],lock['project']]).encode()).hexdigest()
        for i in range(0,len(d),24):
            sub=d.iloc[i:i+24];ids=sub.record.to_numpy(dtype=str)
            path=outdir/f'{i:05d}.npz'
            if path.exists():
                with np.load(path,allow_pickle=False) as f:
                    assert np.array_equal(ids,f['record']) and str(f['key'])==key
                    z=f['z']
            else:
                data=qm.numeric_groups(sub,inp.fields)
                z=np.stack([np.stack([inp.project(native.forward(x),k) for x in inp.from_groups(data,k)]) for k in range(3)])
                assert z.shape==(3,len(sub),432) and np.isfinite(z).all()
                temp=path.with_suffix('.partial')
                with temp.open('wb') as f:np.savez_compressed(f,record=ids,z=z,key=key)
                temp.replace(path)
            chunks.append(z)
            done=min(i+24,len(d));print('NATIVE_PANEL',name,done,len(d),flush=True)
            savej(OUT/'native_progress.json',dict(dataset=name,completed=done,total=len(d),time=time.time(),threads=nt))
        z=np.concatenate(chunks,axis=1)
        pred=forecast(name,heads[name],d,z)
        table=d[['cell','batch','record','y_soc','y_soh','draw_ah']].copy()
        for engine,sets in [('NASM_Q8',pred),('PyTorch_FP16',original)]:
            for model,h in sets.items():
                soc=soctype(name,d,h);m,c=cm.metrics(d,soc,h)
                rows.append(dict(dataset=name,engine=engine,model=model,**m))
                c=c.assign(dataset=name,engine=engine,model=model);details.append(c)
                table[engine+'_'+model+'_soh']=h;table[engine+'_'+model+'_soc']=soc
        table.to_csv(OUT/(name+'_native_predictions.csv.gz'),index=False)
        dd=pd.concat(details)
        for model in ['hybrid','Qwen']:
            e=dd[(dd.dataset==name)&(dd.model==model)]
            for target in ['soc','soh']:
                diff=e.pivot(index='cell',columns='engine',values=target).eval('NASM_Q8-PyTorch_FP16').to_numpy()
                rng=np.random.default_rng(261130)
                bs=rng.choice(diff,(10000,len(diff)),replace=True).mean(axis=1)
                conf.append(dict(dataset=name,model=model,target=target,delta_pp=diff.mean(),lo95=np.quantile(bs,.025),hi95=np.quantile(bs,.975)))
        pd.DataFrame(rows).to_csv(OUT/'assembly_summary.csv',index=False)
        pd.concat(details).to_csv(OUT/'assembly_cells.csv',index=False)
        pd.DataFrame(conf).to_csv(OUT/'assembly_paired_intervals.csv',index=False)
    native.close()
    savej(OUT/'native_complete.json',dict(sha=cm.digest(OUT/'assembly_summary.csv'),records=sum(x['n'] for x in rows if x['engine']=='NASM_Q8' and x['model']=='hybrid'),cells=18))
if __name__=='__main__':
    with threadpool_limits(1):locked_native()
