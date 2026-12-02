import csv
import itertools
import os
from pathlib import Path
import struct
import subprocess
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parent
ZIP=Path(os.environ['BATTERY_PI_APP'])
sys.path.insert(0,str(ZIP))
import measure
import device
import energy


def readcsv(path):
    with path.open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))


def writecsv(path,rows):
    with path.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


class Service:
    def __init__(self,ds,nt):
        env=dict(os.environ,OPENBLAS_NUM_THREADS=str(nt),OMP_NUM_THREADS=str(nt),MKL_NUM_THREADS=str(nt))
        self.p=subprocess.Popen(['taskset','-c','0' if nt==1 else '0-3',sys.executable,str(ROOT/'reg_engine.py'),ds],
                                stdin=subprocess.PIPE,stdout=subprocess.PIPE,env=env)
    def infer(self,x):
        self.p.stdin.write(x)
        self.p.stdin.flush()
        return struct.unpack('<dd',self.p.stdout.read(16))
    def peak(self):
        return measure.Engine.peak(self)
    def close(self):
        self.p.stdin.close()
        assert self.p.wait(timeout=20)==0


def main():
    device.require_pi()
    out=dict(board=device.identity(),latency=[],energy=[],accuracy={},complete=False)
    out['scope']='Warm client: prepared original baseline float64 feature row and measured Ah, before pipe write through 16-byte SoC/SoH reply, includes original normalization. Worker process VmHWM, excludes client and sampler.'
    out['arithmetic']='KIT float64 Ridge; XJTU original float32 Nystroem RBF and Ridge, float64 pairwise distance accumulation before float32 transform. NumPy '+np.__version__
    records=readcsv(ROOT/'schedule.csv')
    datasets={}
    for ds in ('KIT','XJTU'):
        with np.load(ROOT/(ds+'_data.npz'),allow_pickle=False) as z:
            ref=readcsv(ROOT/(ds+'_reference.csv'))
            assert [s['record'] for s in ref]==list(z['test_ids'])
            eng=Service(ds,1)
            vals=np.array([eng.infer(row.tobytes()) for row in z['test']])
            eng.close()
            for r,(s,h) in zip(ref,vals):
                r.update(pi_soc=s,pi_soh=h)
            writecsv(ROOT/(ds+'_predictions.csv'),ref)
            colab=np.array([[float(r['telemetry_baseline_'+t]) for t in ('soc','soh')] for r in ref])
            delta=100*np.max(np.abs(vals-colab),axis=0)
            print('Colab parity',ds,len(ref),delta,flush=True)
            batch=vals
            if ds=='XJTU':
                from reg_engine import Regression
                model=Regression(ROOT,ds)
                w=model.w
                x=z['test'][:,:-1]
                miss=~np.isfinite(x)
                rows=np.column_stack([np.clip((np.where(miss,w['med'],x)-w['med'])/w['scale'],-6,6),miss]).astype(np.float32).astype(np.float64)
                dist=np.maximum(np.einsum('ij,ij->i',rows,rows)[:,None]-2*(rows@model.centers.T)+model.norm2,0).astype(np.float32)
                dist *= -w['gamma']
                np.exp(dist,out=dist)
                h=(((dist@w['norm'].T)@w['coef']+w['bias'])/100).astype(float)
                batch=np.column_stack([np.clip(1-z['test'][:,-1]/(2*np.clip(h,.1,1.4)),0,1),h])
            bdelta=100*np.max(np.abs(batch-colab),axis=0)
            for r,(s,h) in zip(ref,batch):
                r.update(pi_batch_soc=s,pi_batch_soh=h)
            writecsv(ROOT/(ds+'_predictions.csv'),ref)
            print('Colab batch parity',ds,bdelta,flush=True)
            if np.max(bdelta)>.01 or np.max(delta)>.01:raise ValueError('Colab agreement exceeds 0.01 pp')
            out['accuracy'][ds]=dict(n=len(ref),max_soc_abs_delta_pp=float(delta[0]),max_soh_abs_delta_pp=float(delta[1]),
                  batch_max_abs_delta_pp=bdelta.tolist(),single_mean_abs_delta_pp=(100*np.mean(np.abs(vals-colab),axis=0)).tolist())
            datasets[ds]={k:v.tobytes() for k,v in zip(z['dev_ids'],z['dev'])}
    device.save(ROOT/'summary.json',out)
    latency=[]
    for ds,nt in [('KIT',1),('KIT',4),('XJTU',4),('XJTU',1)]:
        timed=[r for r in records if r['dataset']==ds and int(r['threads'])==nt]
        dev=datasets[ds]
        eng=Service(ds,nt)
        for x in list(dev.values())[:2]:eng.infer(x)
        ms=[]
        before=device.platform_readings()
        for r in timed:
            x=dev[r['record']]
            start=time.perf_counter_ns()
            eng.infer(x)
            elapsed=(time.perf_counter_ns()-start)/1e6
            ms.append(elapsed)
            latency.append(dict(**r,ms=elapsed))
        out['latency'].append(dict(dataset=ds,threads=nt,n=len(ms),p50_ms=measure.percentile(ms,.5),p95_ms=measure.percentile(ms,.95),peak_engine_RSS_MiB=eng.peak(),before=before,after=device.platform_readings()))
        class Block:
            def __init__(self):self.count=0
            def __len__(self):return self.count
            def __iter__(self):
                start=time.monotonic()
                for x in itertools.cycle(dev.values()):
                    if self.count>=128 and time.monotonic()-start>=30.:break
                    yield x
                    self.count+=1
        obs=energy.measure(eng,Block(),None,ROOT/f'{ds}_{nt}t_power.csv')
        eng.close()
        if not obs.get('available') or len(obs['channels'])!=12 or obs['read_errors']:
            raise RuntimeError(str(obs))
        obs.update(gross_J=obs['requests']*obs['gross_J_per_estimate'],above_idle_J=obs['requests']*obs['above_idle_J_per_estimate'])
        out['energy'].append(dict(dataset=ds,threads=nt,**obs))
        writecsv(ROOT/'latency_observations.csv',latency)
        device.save(ROOT/'summary.json',out)
        print(ds,nt,ms[0],obs['requests'],'completed',flush=True)
    out['complete']=True
    device.save(ROOT/'summary.json',out)

if __name__=='__main__':
    main()
