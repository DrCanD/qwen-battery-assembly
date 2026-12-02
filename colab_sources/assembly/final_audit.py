"""Verify both standalone NASM outputs and their full-discharge replay."""
from pathlib import Path
import sys,time
O=Path('/content/drive/MyDrive/Research/Qwen_Batarya_SoC_SoH/runs/ASM_Qwen_SoC_SoH_v1')
if __name__=='__main__':
    while not all((O/f).is_file() for f in ['standalone_complete.json','study_complete.json']):time.sleep(10)
import json,os,platform,shutil,subprocess
import importlib.metadata
from types import SimpleNamespace
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
sys.path.insert(0,'/content/battery_asm_v1/experiment')
from experiment import WORK,OUT,cm,kit,frame,savej,development_samples
from deployment import Service,wire
import xjtu_causal_features as ft
import xjtu_locked_test as replay
def main():
    versions={p:importlib.metadata.version(p) for p in ['numpy','pandas','scipy','scikit-learn','torch','transformers','safetensors','huggingface_hub','xgboost','joblib']}
    versions['python']=sys.version;versions['os']=platform.platform();savej(OUT/'runtime_versions.json',versions)
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    dev=dict(development_samples());rows=[];times=[];summary=[];differences=[]
    for n,N in [('KIT',3.),('XJTU',2.)]:
        binary=WORK/('deploy_'+n)/('battery-states-'+n.lower());stored=OUT/(binary.name+'.elf')
        if not binary.is_file():
            binary.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(stored,binary);binary.chmod(0o755)
        assert cm.digest(binary)==cm.digest(stored)
        service=Service(binary);ds=dev[n];inputs=wire(ds);example=service.infer(inputs[0])
        (OUT/(n+'_example.f32')).write_bytes(inputs[0].tobytes())
        savej(OUT/(n+'_example.json'),{'record':str(ds.record.iloc[0]),'input_f32_count':len(inputs[0]),'output_order':['soc_fraction','soh_fraction'],
             'output':example.tolist(),'input_sha256':cm.digest(OUT/(n+'_example.f32')),'binary_sha256':cm.digest(binary)})
        for repeat in range(4):
            for i,x in enumerate(inputs):
                ts=time.perf_counter_ns();service.infer(x);ms=(time.perf_counter_ns()-ts)/1e6
                times.append(dict(dataset=n,record=ds.record.iloc[i],repeat=repeat,ms=ms))
        rss=service.rss();service.close();t=[r['ms'] for r in times if r['dataset']==n]
        summary.append(dict(dataset=n,timed_updates=len(t),p50_ms=np.median(t),p95_ms=np.quantile(t,.95),native_peak_rss_MiB=rss,elf_bytes=binary.stat().st_size))
        d=frame(n,'test');p=pd.read_csv(OUT/(n+'_standalone_predictions.csv.gz'))
        assert np.array_equal(d.record,p.record)
        s=np.clip(1-d.draw_ah.to_numpy()/(N*np.clip(p.soh,.1,1.4)),0,1)
        assert np.max(abs(s-p.soc))<2e-6
        m,details=cm.metrics(d,p.soc,p.soh)
        saved=pd.read_csv(OUT/'standalone_scores.csv').set_index('dataset').loc[n]
        assert max(abs(saved[k]-m[k]) for k in ['soc','soh','worst_soc','worst_soh'])<1.e-8
        base=pd.read_csv(OUT/'matched_readout_cells.csv')
        for m2 in ['PyTorch_FP16_retrained_Qwen','NASM_Q8_retrained_Qwen']:
            old=base[(base.dataset==n)&(base['mode']==m2)].set_index('cell').loc[details.cell]
            row=dict(dataset=n,comparator=m2)
            for target in ['soc','soh']:
                val=details[target].to_numpy()-old[target].to_numpy()
                rng=np.random.default_rng(20261130);bs=rng.choice(val,(10000,len(val))).mean(1)
                row.update({target:val.mean(),target+'_lo':np.quantile(bs,.025),target+'_hi':np.quantile(bs,.975)})
            differences.append(row)
        if n=='KIT':
            with np.load(kit.ROOT/'stream_test.npz') as z:
                assert np.array_equal(z['record'],d.record)
                ix=np.repeat(np.arange(len(d)),z['counts']);q=z['draw'];true=z['y']
                e=100*np.abs(np.clip(1-q/(N*p.soh.to_numpy()[ix]),0.,1.)-true)
                a=pd.DataFrame(dict(cell=d.cell.to_numpy()[ix],i=ix,ae=e,sq=e**2,lo=np.where(true<.25,e,np.nan))).groupby(['cell','i']).mean().groupby('cell').mean()
                rows.append(dict(dataset=n,points=len(ix),cells=len(a),soc=a.ae.mean(),rmse=np.sqrt(a.sq).mean(),low_soc=a.lo.mean(),worst_cell=a.ae.max()))
        else:
            target=OUT/'standalone_stream_xjtu';target.mkdir(exist_ok=True)
            replay.stream(SimpleNamespace(GOAL=target,csv=cm.csv),ft,d,{'NASM_static_Qwen':p.soh.to_numpy()},['NASM_static_Qwen'])
            r=pd.read_csv(target/'stream_record_scores.csv.gz');a=r.groupby('cell')[['mae','mse','low_mae']].mean()
            rows.append(dict(dataset=n,points=int(r.n.sum()),cells=len(a),soc=a.mae.mean(),rmse=np.sqrt(a.mse).mean(),low_soc=a.low_mae.mean(),worst_cell=a.mae.max()))
    pd.DataFrame(times).to_csv(OUT/'standalone_benchmark_observations.csv',index=False)
    pd.DataFrame(summary).to_csv(OUT/'standalone_benchmark.csv',index=False)
    pd.DataFrame(rows).to_csv(OUT/'standalone_stream_scores.csv',index=False)
    pd.DataFrame(differences).to_csv(OUT/'standalone_differences.csv',index=False)
    keys=['study_complete.json','standalone_complete.json','standalone_scores.csv','standalone_stream_scores.csv','standalone_benchmark.csv','standalone_differences.csv',
        'XJTU_standalone_predictions.csv.gz','KIT_standalone_predictions.csv.gz','battery-states-xjtu.elf','battery-states-kit.elf','KIT_example.f32','XJTU_example.f32','runtime_versions.json']
    savej(OUT/'full_study_complete.json',dict(complete=True,test_records=1641,test_cells=18,stream_points=sum(r['points'] for r in rows),
        sha256={f:cm.digest(OUT/f) for f in keys}))
if __name__=='__main__':
    with threadpool_limits(1):main()
