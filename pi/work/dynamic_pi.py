"""Physical board run: two Q8 passes per drive, tracking and time-weighted scoring."""
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import zipfile
import numpy as np

HERE=Path(__file__).resolve().parent
BASE=Path.home()/'qwen_pi5_batarya'
PACKAGE=Path(os.environ['BATTERY_PI_APP'])
sys.path.insert(0,str(PACKAGE))
import measure
import pi_glibc
import device


def csvout(path,rows):
    with path.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def metric(t,e,start,end):
    lo=np.maximum(start,t[:-1])
    hi=np.minimum(end,t[1:])
    keep=(hi>lo)&np.isfinite(e[1:])&np.isfinite(e[:-1])
    if not keep.any():
        return dict(coverage=0.,mae=None,rmse=None,bias=None)
    tt=t[:-1][keep]
    slope=np.diff(e)[keep]/np.diff(t)[keep]
    a=e[:-1][keep]+slope*(lo[keep]-tt)
    b=e[:-1][keep]+slope*(hi[keep]-tt)
    dt=hi[keep]-lo[keep]
    avg=lambda v: float(np.average(v,weights=dt))
    return dict(coverage=float(dt.sum()/(end-start)),mae=avg((np.abs(a)+np.abs(b))*.5),
                rmse=float(np.sqrt(avg((a*a+b*b)*.5))),bias=avg((a+b)*.5))


def main():
    device.require_pi()
    base=Path(os.environ['BATTERY_PI_RUNTIME'])
    cmd,env,abi=pi_glibc.launch(base)
    start=time.monotonic()
    with zipfile.ZipFile(HERE/'dynamic_inputs.zip') as data:
        recs=list(csv.DictReader(io.TextIOWrapper(data.open('records.csv'),encoding='utf8')))
        raw=data.read('paired.f32')
        with (HERE/'engine.stderr').open('wb') as err:
            run=subprocess.run(['taskset','-c','0',*cmd,str(Path(os.environ['BATTERY_PI_MODEL'])),str(base/'KIT.head'),'1','pool'],input=raw,stdout=subprocess.PIPE,stderr=err,env=env,check=True)
        resp=np.frombuffer(run.stdout,'<f8').reshape(len(recs),2,2)
        assert np.isfinite(resp).all() and np.array_equal(resp[:,0],resp[:,1])
        print('Paired Q8 calculations complete:',len(recs)*2,flush=True)
        rows,cap=[],[]
        with zipfile.ZipFile(HERE/'01_dinamik_ham.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=1,allowZip64=True) as zipout:
            for k,r in enumerate(recs):
                with np.load(io.BytesIO(data.read(f'{k:02d}.npz'))) as z:
                    t,q,y=(z[n] for n in ('t','q','y'))
                nom=float(r['nominal'])
                ratio=float(resp[k,0,1])
                capacity=nom*np.clip(ratio,.1,1.4)
                cap.append(dict(**r,raw_capacity_ratio=ratio,qwen_capacity_ah=capacity))
                arrays=dict(time_s=t,draw_ah=q,reference=y)
                for method in ['Coulomb','Qwen']:
                    divisor=np.where(t>=300,capacity,nom) if method=='Qwen' else nom
                    for shift in [0,-2]:
                        state=float(r['verified_initial'])+shift/100-q/divisor
                        limited=np.clip(state,0.,1.)
                        label=method+('_nominal_start' if shift==0 else '_minus2_start')
                        arrays[label+'_raw']=state
                        arrays[label]=limited
                        for kind,out in [('bounded',limited),('raw',state)]:
                            error=100*(out-y)
                            valid=np.flatnonzero(np.isfinite(error))
                            for section,lo,hi in [('all',0,t[-1]),('first10',0,t[-1]*.1),('last10',t[-1]*.9,t[-1]),('after300',300,t[-1])]:
                                rows.append(dict(record=r['record'],cell=r['cell'],group=r['group'],condition=r['condition'],method=method,start_shift_pp=shift,
                                    state=kind,section=section,**metric(t,error,lo,hi),end_error_pp=float(error[-1]) if np.isfinite(error[-1]) else None,
                                    last_valid_error_pp=float(error[valid[-1]]),last_valid_time_s=float(t[valid[-1]]),duration_s=float(t[-1]),
                                    paired_end_difference_pp=100*float((np.clip(state[-1]-.02,0,1)-limited[-1]) if kind=='bounded' else -.02) if shift==0 else None))
                buf=io.BytesIO()
                np.savez(buf,**arrays)
                zipout.writestr(f'{k:02d}.npz',buf.getvalue())
                if (k+1)%10==0: print('Trajectories',k+1,flush=True)
            csvout(HERE/'01_dinamik_kapasite.csv',cap)
            zipout.write(HERE/'01_dinamik_kapasite.csv',arcname='records.csv')
    csvout(HERE/'01_dinamik_kayit_hatalari.csv',rows)
    device.save(HERE/'01_kosu.json',dict(board=device.identity(),elapsed_s=time.monotonic()-start,
        input_sha256=device.sha_file(HERE/'dynamic_inputs.zip'),references_verified=len(recs),physical_inferences=int(len(recs)*2),
        model=base.name,model_sha256=device.sha_file(Path(os.environ['BATTERY_PI_MODEL'])),head_sha256=device.sha_file(base/'KIT.head'),
        binary_sha256=device.sha_file(base/'battery-llama'),same_pair_predictions=True,runtime_abi=abi,threads=1))


if __name__=='__main__':
    main()
