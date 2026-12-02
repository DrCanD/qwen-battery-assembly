"""Grouped development evaluation and frozen two-output inference for XJTU."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBRegressor


GOAL = Path('/content/drive/MyDrive/Research/Qwen_Batarya_SoC_SoH/runs/XJTU_iki_hedef_bir_puan_v1')
PILOT = GOAL.parent/'XJTU_pilot_v1'
SEED = 261129
BASE = ['extra','boost','kernel']
PHYSICAL = BASE + ['mix']


def digest(p):
    h = hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8 << 20),b''):
            h.update(b)
    return h.hexdigest()


def readj(p):
    return json.loads(p.read_text(encoding='utf8'))


def savej(p,data):
    t=p.with_suffix('.tmp')
    t.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf8')
    t.replace(p)


def csv(p,frame):
    t=p.with_suffix('.partial')
    frame.to_csv(t,index=False,float_format='%.10g',compression='gzip' if p.suffix=='.gz' else None)
    t.replace(p)


def key(*items):
    return hashlib.sha256(json.dumps([SEED,*items],separators=(',',':')).encode()).digest()


def table(split,cells=None):
    directory=GOAL/f'features_{split}'
    cells=sorted(cells) if cells is not None else sorted(readj(directory/'audit.json')['cells'])
    parts=[]
    for c in cells:
        p=directory/(c+'.csv.gz')
        assert digest(p)==readj(directory/(c+'.json'))['table_sha256']
        part=pd.read_csv(p)
        assert part.cell.eq(c).all()
        parts.append(part)
    d=pd.concat(parts,ignore_index=True).sort_values(['cell','cycle','record']).reset_index(drop=True)
    assert not d.duplicated(['cell','record']).any()
    return d


def dev_folds(d):
    cells=d[['cell','batch']].drop_duplicates().sort_values('cell')
    skf=StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED)
    mapping={}
    for f,(_,va) in enumerate(skf.split(cells.cell,cells.batch)):
        mapping.update({c:f for c in cells.cell.iloc[va]})
    assert len(mapping)==49
    return mapping


def weight(d):
    counts=d.cell.value_counts()
    w=1/d.cell.map(counts).to_numpy(dtype=float)
    return w/w.mean()


def fit_input(d,cols):
    x=d.reindex(columns=cols).to_numpy(dtype=np.float64)
    cols=[c for c,keep in zip(cols,np.isfinite(x).any(axis=0)) if keep]
    x=d.reindex(columns=cols).to_numpy(dtype=np.float64)
    median=np.nanmedian(x,axis=0)
    lo,hi=np.nanquantile(x,[.10,.90],axis=0)
    scale=np.maximum(hi-lo,np.maximum(np.abs(median)*.0002,1.e-5))
    return {'cols':cols,'median':median,'scale':scale}


def model_x(d,prep):
    x=d.reindex(columns=prep['cols']).to_numpy(dtype=np.float64)
    missing=~np.isfinite(x)
    z=np.clip((np.where(missing,prep['median'],x)-prep['median'])/prep['scale'],-6.,6.)
    return np.column_stack([z,missing.astype(float)]).astype(np.float32)


def metrics(d,sp,hp):
    se=100*(np.asarray(sp)-d.y_soc.to_numpy())
    he=100*(np.asarray(hp)-d.y_soh.to_numpy())
    rows=[]
    for c,ix in d.groupby('cell',sort=True).indices.items():
        s,h=se[ix],he[ix]
        rows.append(dict(cell=c,batch=int(d.batch.iloc[ix[0]]),n=len(ix),soc=np.mean(abs(s)),soh=np.mean(abs(h)),
                         soc_rmse=np.sqrt(np.mean(s*s)),soh_rmse=np.sqrt(np.mean(h*h)),
                         soc_p95=np.quantile(abs(s),.95),soh_p95=np.quantile(abs(h),.95)))
    cells=pd.DataFrame(rows)
    out=cells[['soc','soh','soc_rmse','soh_rmse','soc_p95','soh_p95']].mean().to_dict()
    out.update(worst_soc=cells.soc.max(),worst_soh=cells.soh.max(),both_cells=int(((cells.soc<1)&(cells.soh<1)).sum()),
               cells=len(cells),n=len(d))
    return out,cells


def soc(d,h):
    return np.clip(1-d.draw_ah.to_numpy()/(2*np.clip(np.asarray(h),.1,1.4)),0,1)


def early_features(d):
    return sorted(c for c in d if c.startswith(('c_','p_')))


def fit_capacity(d,methods=BASE):
    prep=fit_input(d,early_features(d))
    x=model_x(d,prep)
    y=d.y_soh.to_numpy()*100
    w=weight(d)
    fitted={'prep':prep}
    if 'extra' in methods:
        model=ExtraTreesRegressor(n_estimators=144,min_samples_leaf=2,max_features=.86,
                                  n_jobs=2,random_state=SEED)
        fitted['extra']=model.fit(x,y,sample_weight=w)
    if 'boost' in methods:
        model=XGBRegressor(n_estimators=530,max_depth=4,learning_rate=.045,subsample=.9,
                           colsample_bytree=.82,min_child_weight=4,reg_lambda=3,tree_method='hist',
                           n_jobs=2,random_state=SEED,objective='reg:squarederror')
        fitted['boost']=model.fit(x,y,sample_weight=w)
    if 'kernel' in methods:
        # Select basis centres with equal cell weight. All transformations fit on training only.
        rng=np.random.default_rng(SEED)
        count=min(1300,len(d))
        idx=rng.choice(len(d),size=count,replace=False,p=w/w.sum())
        a=x[idx]
        distances=np.sum((a-a[rng.permutation(count)])**2,axis=1)
        gamma=1/max(np.median(distances[distances>0]),1.e-6)
        phi=Nystroem(kernel='rbf',gamma=gamma,n_components=min(500,count),random_state=SEED).fit(a)
        z=phi.transform(x)
        reg=Ridge(alpha=.025).fit(z,y,sample_weight=w)
        fitted['kernel']=(phi,reg)
    return fitted


def predict_models(model,d):
    x=model_x(d,model['prep'])
    pred={}
    for label in BASE:
        if label not in model:
            continue
        m=model[label]
        pred[label]=(m[1].predict(m[0].transform(x)) if label=='kernel' else m.predict(x))/100.
    if len(pred)==len(BASE):
        pred['mix']=np.mean([pred[m] for m in BASE],axis=0)
    return pred


def diag():
    manifest=readj(Path('/content/drive/MyDrive/Research/AKIDA_All_Datasets_20261026/final_evaluation_v1/bundles/XJTU_soc/manifest.json'))
    dev=manifest['counts']['development_cells']
    val=readj(PILOT/'pilot/pilot_report.json')['validation_cells']
    groups={b:sorted([c for c in dev if f'_B{b}_' in c and c not in val],key=lambda c:key('diagnostic',c))
            for b in range(1,7)}
    arms={'B1236':[c for b in [1,2,3,6] for c in groups[b][:3]],
          'B123456':[c for b in groups for c in groups[b][:2]]}
    selected=set(val).union(*arms.values())
    print('DIAGNOSTIC_WAIT',sorted(selected),flush=True)
    while not all((GOAL/'features_dev'/(c+'.json')).exists() for c in selected):
        time.sleep(8)
    d=table('dev',selected)
    tr=d[d.cell.isin(set.union(*map(set,arms.values())))]
    budget=min(64,int(tr.cell.value_counts().min()))
    valid=d[d.cell.isin(val)].reset_index(drop=True)
    small=set()
    for c,part in valid.groupby('cell'):
        small.update(sorted(part.record,key=lambda r:key('records',c,r))[:16])
    assert len(valid)==145 and len(small)==32
    out=[]; details=[]
    for composition,ids in arms.items():
        train=d[d.cell.isin(ids)].copy()
        train['rank']=[key('diag_records',c,r) for c,r in zip(train.cell,train.record)]
        train=train.sort_values('rank').groupby('cell',sort=False).head(budget)
        assert len(train)==12*budget
        details.append(dict(composition=composition,cells=ids,per_cell=budget,rows=len(train),
                            min_soh=float(train.y_soh.min()),max_soh=float(train.y_soh.max())))
        for name,pre in [('old20',('b_',)),('charge',('b_','c_')),('dense',('w_','c_'))]:
            prep=fit_input(train,sorted(c for c in train.columns if c.startswith(pre)))
            tree=ExtraTreesRegressor(n_estimators=220,max_features=1.,min_samples_leaf=1,n_jobs=2,random_state=SEED)
            tree.fit(model_x(train,prep),train[['y_soc','y_soh']].to_numpy())
            pp=tree.predict(model_x(valid,prep))
            for nameval,mask in [('v145',np.ones(len(valid),bool)),('v32',valid.record.isin(small).to_numpy())]:
                v=valid[mask].reset_index(drop=True)
                score,cells=metrics(v,pp[mask,0],pp[mask,1])
                for r in cells.to_dict('records')+[dict(cell='MACRO',**score)]:
                    out.append({'training':composition,'inputs':name,'panel':nameval,**r})
        print('DIAGNOSTIC_PASS',composition,budget,flush=True)
    savej(GOAL/'diagnostic_design.json',{'seed':SEED,'arms':details,'validation':val})
    csv(GOAL/'diagnostic_summary.csv',pd.DataFrame(out))
    print(pd.DataFrame(out).query("cell=='MACRO' and panel=='v145'")[['training','inputs','soc','soh']].to_string(index=False),flush=True)


def development():
    while not (GOAL/'features_dev/audit.json').exists():
        time.sleep(8)
    d=table('dev')
    folds=dev_folds(d)
    d['fold']=d.cell.map(folds)
    savej(GOAL/'folds.json',folds)
    for m in PHYSICAL:
        d['h_'+m]=np.nan
    for f in range(5):
        valid=d.fold==f
        mod=fit_capacity(d[~valid])
        pred=predict_models(mod,d[valid])
        for m,h in pred.items(): d.loc[valid,'h_'+m]=h
        print('GROUP_PASS',f,len(d[valid]),{m:round(metrics(d[valid],soc(d[valid],h),h)[0]['soh'],4)
                                          for m,h in pred.items()},flush=True)
    extra={'nominal':np.ones(len(d)),
           'last_reference':d.previous_ref_soh.fillna(d.h_mix).to_numpy()}
    for m,h in extra.items(): d['h_'+m]=h
    for m in ['nominal','last_reference',*PHYSICAL]: d['s_'+m]=soc(d,d['h_'+m])
    result=[]; per=[]
    for m in ['nominal','last_reference',*PHYSICAL]:
        s,c=metrics(d,d['s_'+m],d['h_'+m])
        result.append(dict(model=m,**s)); c['model']=m; per.append(c)
    csv(GOAL/'development_scores.csv',pd.DataFrame(result))
    csv(GOAL/'development_cells.csv',pd.concat(per,ignore_index=True))
    pred_cols=[c for c in d.columns if c.startswith(('h_','s_'))]
    csv(GOAL/'development_predictions.csv.gz',d[['cell','batch','record','cycle','time','fold','y_soc','y_soh','draw_ah',*pred_cols]])
    print('DEVELOPMENT_SCORES',[(s['model'],round(s['soc'],4),round(s['soh'],4)) for s in result],flush=True)
    # Protocol transfer is diagnostic and never participates in primary selection.
    tr=d.batch!=5
    m=fit_capacity(d[tr]); preds=predict_models(m,d[~tr])
    scores=[dict(model=k,**metrics(d[~tr],soc(d[~tr],h),h)[0]) for k,h in preds.items()]
    csv(GOAL/'leave_B5_out.csv',pd.DataFrame(scores))
    fitted=fit_capacity(d)
    tmp=GOAL/'capacity_models.joblib.partial'
    joblib.dump(fitted,tmp,compress=3); tmp.replace(GOAL/'capacity_models.joblib')
    print('DEVELOPMENT_COMPLETE',len(d),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['diagnostic','development'])
    args=parser.parse_args()
    (diag if args.stage=='diagnostic' else development)()
