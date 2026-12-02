"""Paired native CPU benchmarks and chronological whole-discharge SoC audit."""
import json, os, platform, resource, shutil, subprocess, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
sys.path.insert(0,'/content/battery_asm_v1/experiment')
from experiment import OUT,WORK,Native,Inputs,development_samples,model_head,forecast,soctype,frame,savej,cm,qm,kit
from adapt import frozen_test
from transfer import chrono
HERE=Path(__file__).resolve().parent
def build_cpp():
    dst=WORK/'battery_build/battery-cpp'
    cmd=['g++','-O3','-std=c++17','-mavx2','-mfma','-mf16c','-fopenmp',str(HERE/'cpu_reference.cpp'),'-o',str(dst)]
    subprocess.run(cmd,check=True)
    shutil.copyfile(dst,OUT/'battery-cpp.elf')
    return dst,cmd
def audit_energy():
    result={'energy_metric':'package energy in joules, physical measured only','devices':[]}
    for root in ['/sys/class/powercap','/sys/devices/virtual/powercap']:
        if Path(root).is_dir():
            for p in Path(root).glob('*/energy_uj'):
                if os.access(p,os.R_OK):
                    result['devices'].append({'path':str(p),'name':(p.parent/'name').read_text().strip()})
    perf=shutil.which('perf')
    if perf:
        p=subprocess.run([perf,'stat','-e','power/energy-pkg/','--','true'],capture_output=True,text=True)
        result['perf_probe']={'returncode':p.returncode,'stderr':p.stderr.strip()}
    else:result['perf_probe']='perf unavailable'
    return result
def energy_read(devices):
    return {p['path']:int(Path(p['path']).read_text()) for p in devices}
def run_one(exe,inp,name,row,models):
    data=qm.numeric_groups(row,inp.fields)
    z=[];forward=0
    for k in range(3):
        tokens=inp.from_groups(data,k)[0]
        ts=time.perf_counter_ns();h=exe.forward(tokens);forward+=(time.perf_counter_ns()-ts)
        z.append(inp.project(h,k))
    z=np.stack(z)[:,None]
    sets=forecast(name,models[name],row,z)
    soc=soctype(name,row,sets['hybrid'])
    return z,forward/1e6,float(sets['hybrid'][0]),float(soc[0])
def streams():
    names=['NASM_Q8_Qwen','NASM_Q8_hybrid','NASM_Q8_retrained_Qwen','NASM_Q8_retrained_hybrid','PyTorch_FP16_hybrid','NASM_Q8_physical']
    rows=[]
    for n in ['KIT','XJTU']:
        d=frame(n,'test')
        p=pd.read_csv(OUT/(n+'_native_predictions.csv.gz')).set_index('record').loc[d.record]
        rt=pd.read_csv(OUT/(n+'_matched_readout_predictions.csv.gz')).set_index('record').loc[d.record]
        h={m:(p if m+'_soh' in p else rt)[m+'_soh'].to_numpy() for m in names}
        if n=='KIT':
            with np.load(kit.ROOT/'stream_test.npz') as f:
                assert np.array_equal(d.record,f['record'])
                ix=np.repeat(np.arange(len(d)),f['counts']);true=f['y'];draw=f['draw']
                for m,hp in h.items():
                    sp=np.clip(1.-draw/(3*np.clip(hp[ix],.1,1.4)),0.,1.)
                    ae=100*np.abs(sp-true)
                    a=pd.DataFrame(dict(c=d.cell.to_numpy()[ix],i=ix,ae=ae,sq=ae**2,low=np.where(true<.25,ae,np.nan))).groupby(['c','i']).mean().groupby('c').mean()
                    rows.append(dict(dataset=n,model=m,soc=a.ae.mean(),rmse=np.sqrt(a.sq).mean(),low_soc=a.low.mean(),points=len(ix),cells=len(a)))
        else:
            import xjtu_causal_features as ft
            import xjtu_locked_test as replay
            target=OUT/'stream_xjtu';target.mkdir(exist_ok=True)
            replay.stream(SimpleNamespace(GOAL=target,csv=cm.csv),ft,d,h,[names[3]]+[m for m in names if m!=names[3]])
            raw=pd.read_csv(target/'stream_record_scores.csv.gz')
            for m,part in raw.groupby('model'):
                a=part.groupby('cell')[['mae','mse','low_mae']].mean()
                rows.append(dict(dataset=n,model=m,soc=a.mae.mean(),rmse=np.sqrt(a.mse).mean(),low_soc=a.low_mae.mean(),points=int(part.n.sum()),cells=len(a)))
    pd.DataFrame(rows).to_csv(OUT/'native_stream_scores.csv',index=False)
def main():
    original_affinity=sorted(os.sched_getaffinity(0));cpu=original_affinity[0]
    os.sched_setaffinity(0,{cpu});cpp,command=build_cpp()
    asm=WORK/'battery_build/battery-asm'
    engines={'NASM_Q8':asm,'CPP_Q8':cpp};inp=Inputs();dev=development_samples()
    x=inp.input(dev[0][1].iloc[:1],0)[0];outputs=[]
    for name,path in engines.items():
        native=Native(path,1);outputs.append(native.forward(x).copy());native.close()
    cc=np.sum(outputs[0]*outputs[1],axis=1)/(np.linalg.norm(outputs[0],axis=1)*np.linalg.norm(outputs[1],axis=1))
    evidence=dict(cosine_by_state=cc.tolist(),cpu_affinity=original_affinity,pinned_cpu=cpu,compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0],command=command,compiled_sha=cm.digest(cpp),cpp_source_sha=cm.digest(HERE/'cpu_reference.cpp'))
    savej(OUT/'cpp_development_smoke.json',evidence)
    print('CPP_DEV',float(np.min(cc)),float(np.mean(cc)),flush=True)
    assert np.min(cc)>.9,'Reference state mismatch on development data'
    while not all((OUT/f).exists() for f in ['native_complete.json','transfer_complete.json','adapt_complete.json']):time.sleep(10)
    heads={n:model_head(n) for n in ['XJTU','KIT']}
    # Warm both engines then interleave their order at batch one on the same logical CPU.
    handles={n:Native(p,1) for n,p in engines.items()}
    energy=audit_energy();savej(OUT/'energy_counter_audit.json',energy)
    records=[];rng=np.random.default_rng(261130)
    for name,d in dev:
        for engine,handle in handles.items():
            run_one(handle,inp,name,d.iloc[:1],heads)
    for repeat in range(4):
        for dataset,data in dev:
            for j in range(len(data)):
                row=data.iloc[j:j+1];order=list(rng.permutation(list(handles)))
                for engine in order:
                    initial=energy_read(energy['devices']);t=time.perf_counter_ns()
                    z,forward,h,soc=run_one(handles[engine],inp,dataset,row,heads)
                    total=(time.perf_counter_ns()-t)/1e6;end=energy_read(energy['devices']);j_values=[]
                    for path,first in initial.items():
                        diff=end[path]-first
                        if diff<0:diff+=int((Path(path).parent/'max_energy_range_uj').read_text())
                        j_values.append(diff/1e6)
                    records.append(dict(engine=engine,dataset=dataset,record=row.record.iloc[0],repeat=repeat,encoder_ms=forward,pipeline_ms=total,
                                        package_joules=j_values[0] if len(j_values)==1 else np.nan))
                ts=time.perf_counter_ns();model=heads[dataset][1]
                if dataset=='KIT':h=kit.predict_physical(model,row)['wide_partial_ridge0.01']
                else:h=cm.predict_models(model,row)['kernel']
                soctype(dataset,row,h);total=(time.perf_counter_ns()-ts)/1e6
                records.append(dict(engine='Physical_only',dataset=dataset,record=row.record.iloc[0],repeat=repeat,encoder_ms=np.nan,pipeline_ms=total,package_joules=np.nan))
    df=pd.DataFrame(records);df.to_csv(OUT/'paired_cpu_observations.csv',index=False)
    stats=[]
    for n,g in df.groupby('engine'):
        row=dict(engine=n,threads=1,batch=1,n=len(g),p50_ms=g.pipeline_ms.median(),p95_ms=g.pipeline_ms.quantile(.95),forward_p50_ms=g.encoder_ms.median(),forward_p95_ms=g.encoder_ms.quantile(.95),
                 native_peak_rss_MiB=handles[n].rss() if n in handles else np.nan,executable_bytes=engines[n].stat().st_size if n in engines else np.nan,
                 host_python_rss_MiB=int(next(x.split()[1] for x in Path('/proc/self/status').read_text().splitlines() if x.startswith('VmRSS:')))/1024,
                 package_J=g.package_joules.median())
        stats.append(row)
    pd.DataFrame(stats).to_csv(OUT/'paired_cpu_summary.csv',index=False)
    # Cross-check three chronological test observations per cell on a separate fixed sample.
    val=[]
    for n in ['KIT','XJTU']:
        d=frame(n,'test');saved=frozen_test(n,d)
        tseq=chrono(d,n)
        for cell,ix in d.groupby('cell').indices.items():
            ix=ix[np.argsort(tseq[ix],kind='stable')]
            for i in ix[np.unique(np.rint(np.linspace(0,len(ix)-1,3)).astype(int))]:
                row=d.iloc[i:i+1];a=saved[:,i:i+1];z,_,h,soc=run_one(handles['CPP_Q8'],inp,n,row,heads)
                native=forecast(n,heads[n],row,a)
                q=forecast(n,heads[n],row,z)
                cos=np.sum(a*z,axis=2)/(np.linalg.norm(a,axis=2)*np.linalg.norm(z,axis=2))
                val.append(dict(dataset=n,cell=cell,record=row.record.iloc[0],cos_min=float(cos.min()),hybrid_soh_abs_delta_pp=100*abs(h-native['hybrid'][0]),
                   qwen_soh_abs_delta_pp=100*abs(q['Qwen'][0]-native['Qwen'][0]),
                   hybrid_soc_abs_delta_pp=100*abs(soc-soctype(n,row,native['hybrid'])[0])))
    pd.DataFrame(val).to_csv(OUT/'paired_cpp_nasm_test.csv',index=False)
    for h in handles.values():h.close()
    streams()
    savej(OUT/'systems_complete.json',dict(cpp=cm.digest(OUT/'paired_cpp_nasm_test.csv'),timings=cm.digest(OUT/'paired_cpu_summary.csv'),
             stream=cm.digest(OUT/'native_stream_scores.csv'),primary=cm.digest(OUT/'assembly_summary.csv'),adapt=cm.digest(OUT/'matched_readout_scores.csv'),
             transfer=cm.digest(OUT/'native_transfer_summary.csv')))
if __name__=='__main__':
    with threadpool_limits(1):main()
