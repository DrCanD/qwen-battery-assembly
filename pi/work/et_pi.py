import csv
from importlib.metadata import version
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import time
import zipfile
import numpy as np
from reg_pi import readcsv,writecsv,device,energy,measure,ZIP

HERE=Path(__file__).resolve().parent
BASE=Path(os.environ['BATTERY_PI_RUNTIME'])


class Service:
    def __init__(self,ds,nt,mode):
        env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',
                 OMP_NUM_THREADS=str(nt),OPENBLAS_NUM_THREADS=str(nt))
        self.cols=4 if mode=='both' else 2
        self.log=(HERE/f'{ds}_{nt}t_{mode}.log').open('ab')
        self.p=subprocess.Popen(['taskset','-c','0' if nt==1 else '0-3',sys.executable,'-u',str(HERE/'et_engine.py'),ds,str(nt),mode],
                                env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log)
        if self.p.stdout.read(8)!=b'READY!!!':
            raise RuntimeError(f'ET worker failed during load, see {self.log.name}')
    def infer(self,x):
        self.p.stdin.write(x)
        self.p.stdin.flush()
        return struct.unpack('<'+'d'*self.cols,self.p.stdout.read(8*self.cols))
    def peak(self):return measure.Engine.peak(self)
    def close(self):
        self.p.stdin.close()
        assert self.p.wait(timeout=45)==0
        self.log.close()


def main():
    device.require_pi()
    blockdir=Path(os.environ['BATTERY_ET_BLOCKS'])
    exported=readcsv(HERE/'export_check.csv')
    assert len(exported)==28
    for row in exported:
        path=blockdir/('block%02d.pte'%int(row['layer']))
        assert device.sha_file(path)==row['colab_sha256']==row['sha256']
    info=dict(complete=False,accuracy={},latency=[],energy=[],preflight=[],board=device.identity(),
              arithmetic='Q8_0 stored values and original FP16 scales unpacked to FP32 before export. XNNPACK FP32 blocks, FP16-rounded numeric embeddings, original C++ readout coefficients with FP64 final sum.',
              scope='Warm 215 float32 input through binary IPC and SoC/SoH output; three projections together, 28 resident programs. VmHWM of worker process. Input acquisition, 300s prefix, feature preparation, model loading excluded.',
              packages={'torch':version('torch'),'executorch':version('executorch')},threads='PyTorch and XNNPACK pools explicitly set and checked against CPU affinity.')
    with zipfile.ZipFile(ZIP) as z:
        bundle=json.loads(z.read('data/lock.json'))
        panels={}
        for ds in ('KIT','XJTU'):
            ref=readcsv(HERE/(ds+'_et_reference.csv'))
            payload=z.read('data/'+ds+'.f32')
            assert device.sha_file(BASE/(ds+'.head'))==json.loads((HERE/'et_heads.json').read_text())[ds]['fixed']
            assert device.sha_file(HERE/(ds+'_et_calibrated.head'))==json.loads((HERE/'et_heads.json').read_text())[ds]['calibrated']
            import hashlib
            assert hashlib.sha256(payload).hexdigest()==bundle['payload_sha256'][ds+'.f32']
            import io
            ids=list(csv.DictReader(io.StringIO(z.read('data/'+ds+'.csv').decode())))
            assert [r['record'] for r in ref]==[r['record'] for r in ids]
            panels[ds]=(ref,payload)
    labels=('ET_fixed_soc','ET_fixed_soh','ET_calibrated_soc','ET_calibrated_soh')
    # Colab's own timing audit used row zero and the middle row, fixed prospectively.
    for ds,(ref,payload) in panels.items():
        eng=Service(ds,1,'both')
        for i in [0,len(ref)//2]:
            r=ref[i]
            start=time.monotonic()
            actual=eng.infer(measure.block(payload,i))
            delta=100*(np.array(actual)-[float(r[n]) for n in labels])
            info['preflight'].append(dict(dataset=ds,record=r['record'],delta_pp=delta.tolist(),outputs=list(actual),elapsed_s=time.monotonic()-start))
            print('ET fixed examples',ds,r['record'],delta.tolist(),info['preflight'][-1]['elapsed_s'],flush=True)
            if np.max(abs(delta))>.1:raise ValueError('Fixed numerical check exceeds 0.1 pp')
        eng.close()
    device.save(HERE/'summary.json',info)
    for ds,(ref,payload) in panels.items():
        dest=HERE/(ds+'_et_pi_predictions.csv')
        prior=readcsv(dest) if dest.exists() else []
        assert [r['record'] for r in prior]==[r['record'] for r in ref[:len(prior)]]
        eng=Service(ds,1,'both')
        with dest.open('a',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=[*ref[0].keys(),*['pi_'+n for n in labels]])
            if not prior:w.writeheader()
            start=time.monotonic()
            for i in range(len(prior),len(ref)):
                actual=eng.infer(measure.block(payload,i))
                if not np.isfinite(actual).all():raise RuntimeError('Nonfinite prediction')
                w.writerow(dict(**ref[i],**dict(zip(['pi_'+n for n in labels],actual))))
                if (i+1)%50==0 or i+1==len(ref):
                    f.flush()
                    print('ET accuracy',ds,i+1,len(ref),'elapsed_s',round(time.monotonic()-start,2),flush=True)
        eng.close()
        info['accuracy'][ds]=len(readcsv(dest))
        device.save(HERE/'summary.json',info)
    rawlat=[]
    schedule=readcsv(HERE/'schedule.csv')
    for ds,nt in [('KIT',1),('KIT',4),('XJTU',4),('XJTU',1)]:
        dev=(BASE/(ds+'_four.f32')).read_bytes()
        refs=readcsv(BASE/(ds+'_reference.csv'))
        idx={r['record']:i for i,r in enumerate(refs)}
        for mode in ['fixed','calibrated']:
            eng=Service(ds,nt,mode)
            for j in [0,1]:eng.infer(measure.block(dev,j))
            ms=[]
            before=device.platform_readings()
            for r in [p for p in schedule if p['dataset']==ds and int(p['threads'])==nt]:
                x=measure.block(dev,idx[r['record']])
                start=time.perf_counter_ns()
                eng.infer(x)
                dt=(time.perf_counter_ns()-start)/1e6
                ms.append(dt)
                rawlat.append(dict(**r,head=mode,ms=dt))
            info['latency'].append(dict(dataset=ds,threads=nt,head=mode,n=len(ms),p50_ms=measure.percentile(ms,.5),p95_ms=measure.percentile(ms,.95),
                peak_engine_RSS_MiB=eng.peak(),before=before,after=device.platform_readings()))
            block=[measure.block(dev,j) for j in (0,1,2,3,3,2,1,0)]
            obs=energy.measure(eng,block,None,HERE/f'{ds}_{nt}t_{mode}_power.csv')
            if not obs.get('available') or obs['read_errors'] or len(obs['channels'])!=12:raise RuntimeError(str(obs))
            obs.update(gross_J=obs['requests']*obs['gross_J_per_estimate'],above_idle_J=obs['requests']*obs['above_idle_J_per_estimate'])
            info['energy'].append(dict(dataset=ds,threads=nt,head=mode,**obs))
            eng.close()
            writecsv(HERE/'latency_observations.csv',rawlat)
            device.save(HERE/'summary.json',info)
            print('ET bench',ds,nt,mode,info['latency'][-1]['p50_ms'],flush=True)
    info['complete']=True
    device.save(HERE/'summary.json',info)

if __name__=='__main__':
    main()
