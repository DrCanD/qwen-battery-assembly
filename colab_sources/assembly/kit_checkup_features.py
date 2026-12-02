"""Predictor inputs come from preceding measured charge and a fixed discharge prefix."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import kit_reference_waveforms as wave
import xjtu_causal_features as original


def charge_runs(a):
    active=np.flatnonzero((a[:,2]>.045)&np.isfinite(a).all(axis=1))
    if len(active)<2: return []
    gaps=(np.diff(active)>1)|(np.diff(a[active,0])>4)
    groups=np.split(active,np.flatnonzero(gaps)+1)
    return [a[g] for g in groups if len(g)>40 and a[g[-1],0]-a[g[0],0]>=120 and np.max(a[g,1])>=4.14]


def charge_dict(c):
    return {'t_s':c[:,0]-c[0,0],'voltage_v':c[:,1],'current_a':-c[:,2],'temperature_c':c[:,3]}


def measured_partial(c):
    t,v,i,temp=c.T
    q=original.cumulative(t,i)
    vv=pd.Series(v).rolling(7,min_periods=1,center=True).median().to_numpy()
    ii=pd.Series(i).rolling(7,min_periods=1,center=True).median().to_numpy()
    # Each descriptor is a partial measured interval; never use the total charge.
    out={'k_start_v':np.median(v[:4]),'k_end_v':np.median(v[-4:]),
         'k_mean_temp':np.nanmedian(temp),'k_rate':np.quantile(i,.7)}
    hits={}
    for k in [305,310,315,320,325,330,335,340,345,350,355,360,365,370,375,380,385,390,395,400,405,410,415,418]:
        level=k/100.
        idx=np.flatnonzero((vv[:-1]<level)&(vv[1:]>=level))
        if len(idx):
            j=idx[0]; u=(level-vv[j])/(vv[j+1]-vv[j]); hits[k]=q[j]+u*(q[j+1]-q[j])
    cv0=np.flatnonzero(vv>=4.185)
    if cv0.size:
        b=int(cv0[0])
        for value in [80,60,50,40,35,30,25,20,18]:
            threshold=value/100.
            down=np.flatnonzero((ii[b:-1]>threshold)&(ii[b+1:]<=threshold)&(vv[b+1:]>=4.17))
            if len(down):
                j=b+down[0]; u=(ii[j]-threshold)/(ii[j]-ii[j+1]);hits[1000+value]=q[j]+u*(q[j+1]-q[j])
    for start in [310,320,330,340,345,350,355,360,365,370,375,380,385,390,395,400,405,410,415,418]:
        for stop in [start+5,365,380,395,405,415,418,1050,1030,1020]:
            if start in hits and stop in hits and stop>start and hits[stop]>hits[start]:
                out[f'k_part_{start}_{stop}']=hits[stop]-hits[start]
    return out


def telemetry(past,b):
    past=np.asarray(past,float)
    assert np.max(past[:,0])<0 and np.all(np.diff(past[:,0])>0)
    # Physically cut the signal before handing it to any predictive feature code.
    front=np.asarray(b[b[:,0]<=300.],float)
    t,v,src_i,temp=front.T
    assert t[0]==0 and t[-1]==300.
    q=original.cumulative(t,-src_i)
    out=original.prefix_signature(t,v,-src_i,temp,q,300.)
    for stop in [10,30,60,120,180,240,300]:
        j=t<=stop
        out[f'k_prefix_v{stop}']=np.median(v[j][-4:])
    runs=charge_runs(past)
    out.update(original.charge_signature([]))
    out['k_runs']=len(runs)
    if runs:
        last=runs[-1]
        out.update(original.charge_signature([charge_dict(last)]))
        out.update(measured_partial(last))
        # A brief final top-up may follow a longer measured CC/CV charge.
        largest=max(runs,key=lambda c:np.ptp(c[:,1]))
        out.update({'l_'+k[2:]:v for k,v in measured_partial(largest).items()})
        rest=past[past[:,0]>last[-1,0]]
        if len(rest):
            zero=np.abs(rest[:,2])<.045
            if zero.all():
                tr=rest[:,0]-rest[0,0]
                out.update(c_rest_v0=rest[0,1],c_rest_end_v=rest[-1,1],c_rest_s=tr[-1])
                for s in [10,30,60,120,300]:
                    if tr[-1]>=s: out[f'c_rest_v{s}']=rest[np.searchsorted(tr,s,'right')-1,1]
    return out


def stable_key(cell,record,t):
    payload=json.dumps([261129,cell,record,float(t)],separators=(',',':')).encode()
    return hashlib.sha256(payload).digest()


def replay(b,h,cell,rid,ix,ds,feat):
    t,v,raw_i,temp=np.asarray(b,float).T
    draw=original.cumulative(t,-raw_i)
    label=1-draw/(3*h)
    rec={'t_s':t,'voltage_v':v,'current_a':-raw_i,'temperature_c':temp,
         'metadata':{'soc_reference':{'usable':True,'primary_ranking_eligible':True,'values':label}}}
    windows=list(feat.soc_windows(rec,max_windows=len(ix)))
    assert len(windows)==len(ix)>0,(rid,len(windows),len(ix))
    frozen=np.asarray(ds['X'][ix]); checked=np.array([x for x,_,_ in windows])
    # Float32 cached waveforms reproduce the frozen samples and labels.
    dx=np.max(np.abs(checked-frozen));dy=np.max(np.abs([w[1]-y for w,y in zip(windows,ds['y'][ix])]))
    assert dx<6e-5 and dy<2e-7,(rid,float(dx),float(dy))
    ends=np.array([w[2]['window_end_s'] for w in windows])
    eligible=np.flatnonzero(ends>=300.)
    j=min(eligible,key=lambda k:stable_key(cell,rid,ends[k])); pos=np.searchsorted(t,ends[j])
    grid=np.arange(300.,t[-1]+1.e-8,60.)
    k=np.searchsorted(t,grid,'right')-1
    return {'time':ends[j],'draw_ah':draw[pos],'y_soc':ds['y'][ix[j]],'y_soh':h,
            'windows':len(ix),'eligible_windows':len(eligible),'max_dx':dx,'max_dy':dy},draw[k],label[k]


def main(split):
    root=wave.ROOT
    if split=='test' and not (root/'model_lock.json').exists(): raise RuntimeError('Missing model lock')
    folder=root/('waves_'+split); receipt=wave.js(folder/'complete.json')
    ds=wave.load_bundle('soc',split,wave.manifest('soc'))
    ids={}
    for j,r in enumerate(ds['record_id']):ids.setdefault(str(r),[]).append(j)
    with tempfile.TemporaryDirectory() as tmp:
        _,feat=wave.original_adapter(Path(tmp))
        rows=[]; grids={}; truth={}
        for ci,cell in enumerate(receipt['cells'],1):
            key=cell.split('/')[-1]; fn=folder/(key+'.npz')
            assert wave.digest(fn)==wave.js(folder/(key+'.json'))['sha256']
            with np.load(fn,allow_pickle=False) as z:
                for j,rid in enumerate(z['record'].tolist()):
                    a,b=z['a'+str(j)],z['b'+str(j)]
                    pred=telemetry(a,b)
                    row,draw,y=replay(b,z['health'][j],cell,rid,ids[rid],ds,feat)
                    row.update(pred,cell=cell,record=rid,batch=int(key[1:4]),replicate=int(key.split('_')[1]))
                    rows.append(row);grids[rid]=draw;truth[rid]=y
            print('KIT_FEATURE',split,ci,len(receipt['cells']),cell,flush=True)
    d=pd.DataFrame(rows).sort_values(['cell','record']).reset_index(drop=True)
    assert not d.record.duplicated().any() and len(d)==receipt['records']
    table=root/f'features_{split}.csv.gz'
    d.to_csv(table,index=False,float_format='%.12g')
    sg=root/f'stream_{split}.npz'
    with sg.open('wb') as f:
        np.savez_compressed(f,record=d.record.to_numpy(dtype=str),counts=np.array([len(grids[r]) for r in d.record]),
                            draw=np.concatenate([grids[r] for r in d.record]),y=np.concatenate([truth[r] for r in d.record]))
    wave.savej(root/f'feature_audit_{split}.json',{'table':wave.digest(table),'stream':wave.digest(sg),
       'rows':len(d),'cells':d.cell.nunique(),'matched_frozen_windows':int(d.windows.sum()),
       'minimum_charge_availability':float(d.c_available.min()),'charge_coverage':float(d.c_available.mean()),
       'max_frozen_X_abs_difference':float(d.max_dx.max()),'max_frozen_y_abs_difference':float(d.max_dy.max()),
       'wave_extractor':receipt['script'],'features_code':wave.digest(__file__)})
    print('KIT_FEATURES_DONE',split,len(d),d.c_available.mean(),int(d.windows.sum()),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('split',choices=['dev','test']);main(parser.parse_args().split)
