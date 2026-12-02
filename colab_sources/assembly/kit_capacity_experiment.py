"""KIT two-target experiment. Fit with development cells, lock, then score holdout."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
from scipy.linalg import solve
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.metrics.pairwise import rbf_kernel
from threadpoolctl import threadpool_limits

import kit_reference_waveforms as wave
import xjtu_capacity_models as cm
import xjtu_qwen_capacity as qm

ROOT=wave.ROOT
SOURCE_MODEL=cm.GOAL
SEEDS=qm.SEEDS
PHYS_GROUPS=['previous_charge','wide_partial','broadest_charge','discharge_voltage','all_telemetry']


def table(split):
    if split=='test' and not (ROOT/'model_lock.json').exists(): raise RuntimeError('Missing model lock')
    audit=wave.js(ROOT/f'feature_audit_{split}.json')
    src=ROOT/f'features_{split}.csv.gz'
    assert audit['table']==wave.digest(src)
    d=pd.read_csv(src)
    assert len(d)==audit['rows'] and d.cell.nunique()==audit['cells'] and not d.record.duplicated().any()
    return d


def encoded(d,split):
    path=ROOT/f'qwen_{split}.npz'; ident=ROOT/f'encoded_{split}.json'
    identity={'feature_table':wave.digest(ROOT/f'features_{split}.csv.gz'),'revision':qm.REV,
              'seeds':SEEDS,'encoder_code':wave.digest(qm.__file__)}
    if path.exists() and ident.exists() and wave.js(ident)['identity']==identity and wave.digest(path)==wave.js(ident)['sha']:
        with np.load(path) as z:
            assert np.array_equal(z['record'],d.record);return z['h']
    z=qm.Encoder().encode(d)
    assert z.shape==(3,len(d),432) and np.isfinite(z).all()
    with path.open('wb') as f: np.savez_compressed(f,record=d.record.to_numpy(dtype=str),h=z)
    wave.savej(ident,{'identity':identity,'sha':wave.digest(path)})
    print('KIT_FROZEN_ENCODER',split,z.shape,flush=True)
    return z


def getcols(d,g):
    if g=='previous_charge': return [c for c in d if c.startswith(('k_part_','k_prefix_v'))]
    if g=='broadest_charge': return [c for c in d if c.startswith(('l_part_','k_prefix_v'))]
    if g=='wide_partial': return [c for c in d if c.startswith(('k_part_','l_part_')) and c.rsplit('_',1)[1] in ['415','418','1050','1030','1020']]
    if g=='discharge_voltage':return [c for c in d if c.startswith('p_v') or c.startswith('k_prefix_v')]
    return [c for c in d if c.startswith(('c_','p_','k_','l_'))]


def scale_fit(d,cols):
    x=d.reindex(columns=cols).to_numpy(float)
    coverage=np.isfinite(x).mean(axis=0)
    selected=[c for c,good in zip(cols,coverage>=.7) if good]
    x=d.reindex(columns=selected).to_numpy(float)
    if not x.size: return None
    med=np.nanmedian(x,axis=0)
    scale=np.nanquantile(x,.85,axis=0)-np.nanquantile(x,.15,axis=0)
    keep=scale>np.maximum(1.e-6,1.e-5*abs(med))
    if not keep.any(): return None
    return [np.asarray(selected)[keep].tolist(),med[keep],scale[keep]]


def transform(d,prep):
    cols,med,scale=prep
    x=d.reindex(columns=cols).to_numpy(float)
    return np.clip((np.where(np.isfinite(x),x,med)-med)/scale,-12.,12.)


def physical_models(d):
    w=cm.weight(d); y=d.y_soh.to_numpy()
    all_models={}
    for group in PHYS_GROUPS:
        prep=scale_fit(d,getcols(d,group))
        if prep is None:continue
        x=transform(d,prep)
        for alpha in [.01,.5,10.]:
            m=Ridge(alpha=alpha).fit(x,y,sample_weight=w)
            all_models[f'{group}_ridge{alpha}']=(prep,'reg',m)
        for k in [2,4,7]:
            if k>=min(x.shape):continue
            model=PLSRegression(n_components=k,scale=False)
            model.fit(x,y)
            all_models[f'{group}_pls{k}']=(prep,'reg',model)
        dist=np.sum((x-x[np.random.default_rng(261129).permutation(len(x))])**2,axis=1)
        gamma=1/max(np.median(dist[dist>0]),1e-8)
        K=rbf_kernel(x,x,gamma=gamma)
        ym=np.average(y,weights=w)
        for reg in [.003,.03]:
            a=solve(K+np.diag(reg/w),y-ym,assume_a='pos')
            all_models[f'{group}_rbf{reg}']=(prep,'kernel',(x,gamma,a,ym))
    return all_models


def predict_physical(fits,d):
    out={}
    for name,(prep,tag,m) in fits.items():
        x=transform(d,prep)
        if tag=='reg':out[name]=np.asarray(m.predict(x)).reshape(-1)
        else:
            train,gamma,alpha,offset=m;out[name]=rbf_kernel(x,train,gamma=gamma)@alpha+offset
    return out


def fitted(d,z):
    y=d.y_soh.to_numpy();w=cm.weight(d)
    return {'physics':physical_models(d),'old_architecture':cm.fit_capacity(d,methods=['kernel']),
            'readouts':[qm.fit_readout(z[k],y,w,seed) for k,seed in enumerate(SEEDS)]}


def predictions(model,d,z):
    out=predict_physical(model['physics'],d)
    out['original_kernel']=cm.predict_models(model['old_architecture'],d)['kernel']
    q=np.mean([qm.predict_readout(m,z[k]) for k,m in enumerate(model['readouts'])],axis=0)
    phys=list(out)
    for name in phys:
        for w in [.25,.5,.75]:
            out[f'Q{int(w*100)}_{name}']=w*q+(1-w)*out[name]
    out['Qwen']=q
    return out


def soc(d,h):return np.clip(1-d.draw_ah.to_numpy()/(3*np.clip(h,.1,1.4)),0.,1.)


def metric_rows(d,outputs):
    rows=[];cells=[]
    for name,h in outputs.items():
        m,detail=cm.metrics(d,soc(d,h),h)
        rows.append({'model':name,**m})
        detail.insert(0,'model',name);cells.append(detail)
    return pd.DataFrame(rows),pd.concat(cells,ignore_index=True)


def fold_ids(d):
    fold=(d.batch+d.replicate)%2
    for i in [0,1]:
        assert d[fold==i].cell.nunique()==12 and d[fold==i].batch.nunique()==12
        assert set(d.loc[fold==i,'cell']).isdisjoint(d.loc[fold!=i,'cell'])
    return fold.to_numpy()


def state_pins():
    import kit_checkup_features as feat
    import xjtu_causal_features as ft
    source_lock=wave.js(SOURCE_MODEL/'model_lock.json')
    for k,file in [('physical_weights','capacity_models.joblib'),('qwen_weights','qwen_readouts.joblib')]:
        assert source_lock['sha'][k]==wave.digest(SOURCE_MODEL/file)
    assert source_lock['primary']=='qwen_kernel'
    return {'experiment':wave.digest(__file__),'raw':wave.digest(wave.__file__),
            'features':wave.digest(feat.__file__),'source_features':wave.digest(ft.__file__),
            'fixed_qwen':wave.digest(qm.__file__),'source_models':wave.digest(cm.__file__),
            'xjtu_lock':wave.digest(SOURCE_MODEL/'model_lock.json'),'qwen_revision':qm.REV,
            'source_manifests':wave.PIN}


def development():
    d=table('dev');z=encoded(d,'dev');fold=fold_ids(d);out={}
    path=ROOT/'model_lock.json'
    if path.exists():
        assert wave.js(path)['pins']==state_pins()
        print('KIT_ALREADY_LOCKED',flush=True);return
    for i in [0,1]:
        tr=fold!=i;va=~tr
        model=fitted(d[tr],z[:,tr])
        pred=predictions(model,d[va],z[:,va])
        for k,p in pred.items():
            if k not in out:out[k]=np.full(len(d),np.nan)
            out[k][va]=p
        print('KIT_OOF_FOLD',i,len(d[va]),flush=True)
    out={k:v for k,v in out.items() if np.isfinite(v).all()}
    sc,per=metric_rows(d,out); sc['objective']=sc[['soc','soh']].max(axis=1)
    sc=sc.sort_values(['objective','model'])
    sc.to_csv(ROOT/'development_scores.csv',index=False);per.to_csv(ROOT/'development_cells.csv.gz',index=False)
    oof=d[['cell','record','batch','replicate','y_soc','y_soh','draw_ah']].copy()
    oof['fold']=fold
    oof=pd.concat([oof,pd.DataFrame(out)],axis=1);oof.to_csv(ROOT/'development_oof.csv.gz',index=False)
    eligible=sc[sc.model.str.startswith(('Q25_','Q50_','Q75_'))].iloc[0]
    physics=sc[~sc.model.str.startswith('Q')].iloc[0]
    print('KIT_OOF_TOP',sc.head(8)[['model','soc','soh','worst_soh']].to_string(index=False),flush=True)
    print('KIT_SELECTED_CANDIDATE',eligible.model,eligible.soc,eligible.soh,flush=True)
    if eligible.objective>=1:
        print('KIT_DEVELOPMENT_GATE_OPEN',flush=True);return
    model=fitted(d,z)
    tmp=ROOT/'kit_weights.partial';dst=ROOT/'kit_weights.joblib'
    joblib.dump(model,tmp,compress=3);tmp.replace(dst)
    pins=state_pins()
    frozen={'version':1,'utc':pd.Timestamp.now(tz='UTC').isoformat(),'primary':eligible.model,
            'physics':physics.model,'qwen':'Qwen','matched_architecture':'Q50_original_kernel',
            'prespecified_zero_shot':'XJTU_zero_shot','criterion':'cell-macro MAE of both targets <1 percentage point',
            'selection':'minimize maximum of cell-macro SoC and SoH MAE across grouped development predictions among nonzero-weight Qwen hybrids',
            'dev_soc':float(eligible.soc),'dev_soh':float(eligible.soh),'pins':pins,
            'dev_feature_audit':wave.digest(ROOT/'feature_audit_dev.json'),'dev_oof':wave.digest(ROOT/'development_oof.csv.gz'),
            'weights_sha256':wave.digest(dst),'health_definition':'Q_ref/3Ah','soc_start':1.0,
            'primary_time_s':300,'nominal_Ah':3.,'development_cells':sorted(d.cell.unique()),
            'other_outputs':['Qwen','Q50_original_kernel',physics.model,'XJTU_zero_shot','nominal']}
    wave.savej(path,frozen)
    print('KIT_LOCKED',eligible.model,physics.model,flush=True)


def zero_shot(d,z):
    p=cm.predict_models(joblib.load(SOURCE_MODEL/'capacity_models.joblib'),d)['kernel']
    models=joblib.load(SOURCE_MODEL/'qwen_readouts.joblib')
    q=np.mean([qm.predict_readout(m,z[k]) for k,m in enumerate(models)],axis=0)
    return .5*(p+q)


def stream_test(d,outputs):
    with np.load(ROOT/'stream_test.npz') as z:
        assert np.array_equal(d.record,z['record'])
        idx=np.repeat(np.arange(len(d)),z['counts'])
        cell=d.cell.to_numpy()[idx]; true=z['y']; draw=z['draw']
        rows=[];detail=[]
        for model,h in outputs.items():
            sp=np.clip(1-draw/(3*np.clip(h[idx],.1,1.4)),0,1)
            ae=100*np.abs(sp-true)
            df=pd.DataFrame({'cell':cell,'rid':idx,'ae':ae,'sq':ae**2,'low':np.where(true<.25,ae,np.nan)})
            av=df.groupby(['cell','rid']).mean().groupby('cell').mean()
            rows.append(dict(model=model,soc=av.ae.mean(),rmse=np.sqrt(av.sq).mean(),low_soc=av.low.mean(),
                             worst_cell=av.ae.max(),points=len(df),cells=len(av)))
            av['model']=model;detail.append(av.reset_index())
    pd.DataFrame(rows).to_csv(ROOT/'stream_scores.csv',index=False)
    pd.concat(detail).to_csv(ROOT/'stream_cells.csv',index=False)
    return rows


def score():
    lock=wave.js(ROOT/'model_lock.json')
    assert lock['pins']==state_pins() and lock['weights_sha256']==wave.digest(ROOT/'kit_weights.joblib')
    d=table('test');assert d.cell.nunique()==12 and set(d.cell).isdisjoint(lock['development_cells'])
    assert wave.js(ROOT/'feature_audit_test.json')['wave_extractor']==lock['pins']['raw']
    z=encoded(d,'test');model=joblib.load(ROOT/'kit_weights.joblib')
    pred=predictions(model,d,z)
    names=list(dict.fromkeys([lock['primary'],lock['physics'],lock['qwen'],lock['matched_architecture']]))
    out={k:pred[k] for k in names}
    out['XJTU_zero_shot']=zero_shot(d,z);out['nominal']=np.ones(len(d))
    sc,per=metric_rows(d,out)
    sc.to_csv(ROOT/'test_scores.csv',index=False);per.to_csv(ROOT/'test_cells.csv',index=False)
    pp=d[['cell','batch','record','time','y_soc','y_soh','draw_ah']].copy()
    for k,h in out.items():pp[k+'_soc']=soc(d,h);pp[k+'_soh']=h
    pp.to_csv(ROOT/'test_predictions.csv.gz',index=False)
    stream=stream_test(d,out)
    primary=sc.set_index('model').loc[lock['primary']].to_dict()
    receipt={'status':'complete','primary':lock['primary'],'metrics':primary,
             'both_below_1':max(primary['soc'],primary['soh'])<1,'models':sc.to_dict('records'),
             'stream':stream,'development':{'soc':lock['dev_soc'],'soh':lock['dev_soh']},
             'scope':'25C 1A checkups, verified full-charge start, 300s plus preceding measured partial charge, no previous measured capacity',
             'lock':wave.digest(ROOT/'model_lock.json'),'files':{k:wave.digest(ROOT/k) for k in
              ['test_scores.csv','test_cells.csv','test_predictions.csv.gz','stream_scores.csv','stream_cells.csv','feature_audit_test.json']}}
    wave.savej(ROOT/'final_receipt.json',receipt)
    print('KIT_FINAL',json.dumps(receipt['metrics']),flush=True)
    print(sc[['model','soc','soh','both_cells']].to_string(index=False),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['dev','score']);a=parser.parse_args()
    with threadpool_limits(limits=1):
        if a.stage=='dev':development()
        else:score()
