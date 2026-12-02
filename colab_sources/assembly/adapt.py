"""Development-only Q8 readout training and matched native transfer curves."""
import sys, time, json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
sys.path.insert(0,'/content/battery_asm_v1/experiment')
from experiment import OUT, WORK, Inputs, Native, cached, forecast, model_head, soctype, savej, cm, qm, kit, NOM
from transfer import panels, run_direction, summarize, DRAWS
def collect(name,d,inp,native):
    folder=OUT/('development_native_'+name);folder.mkdir(exist_ok=True)
    zs=[]
    for i in range(0,len(d),16):
        sub=d.iloc[i:i+16];ids=sub.record.to_numpy(dtype=str);p=folder/f'{i:04d}.npz'
        if p.is_file():
            with np.load(p,allow_pickle=False) as f:
                assert np.array_equal(f['record'],ids) and str(f['elf'])==cm.readj(OUT/'native_lock.json')['elf_sha256']
                z=f['z']
        else:
            g=qm.numeric_groups(sub,inp.fields)
            z=np.stack([np.stack([inp.project(native.forward(x),k) for x in inp.from_groups(g,k)]) for k in range(3)])
            assert np.isfinite(z).all()
            with p.with_suffix('.partial').open('wb') as f:np.savez_compressed(f,record=ids,z=z,elf=cm.readj(OUT/'native_lock.json')['elf_sha256'])
            p.with_suffix('.partial').replace(p)
        zs.append(z)
        savej(OUT/'native_development_progress.json',dict(dataset=name,done=min(i+16,len(d)),total=len(d)))
    return np.concatenate(zs,axis=1)
def frozen_test(name,d):
    z=[]
    for i in range(0,len(d),24):
        p=OUT/('checkpoints_'+name)/f'{i:05d}.npz'
        while not p.exists():time.sleep(8)
        with np.load(p,allow_pickle=False) as f:
            assert np.array_equal(f['record'],d.record.iloc[i:i+24])
            z.append(f['z'])
    return np.concatenate(z,axis=1)
def fit(kind,x,y,w,seed):
    if kind=='original_head':return qm.fit_readout(x,y,w,seed)
    mu=np.average(x,axis=0,weights=w);sd=np.maximum(np.sqrt(np.average((x-mu)**2,axis=0,weights=w)),.0005)
    z=np.clip((x-mu)/sd,-8.,8.)
    return (mu,sd,Ridge(alpha=.02*w.sum()).fit(z,y,sample_weight=w))
def apply(kind,m,x):
    if kind=='original_head':return qm.predict_readout(m,x)
    mu,sd,reg=m;return reg.predict(np.clip((x-mu)/sd,-8.,8.))
def calibrate(name,v,dev,fp,test,fp_test):
    ix=v['source'];train=v['dev'].iloc[ix].reset_index(drop=True);d=v['test']
    fold=train.cell.map(cm.dev_folds(train)).to_numpy() if name=='XJTU' else kit.fold_ids(train)
    ws=cm.weight(train);y=train.y_soh.to_numpy()
    devscores=[];fitted={}
    for numerical,reprs in [('NASM_Q8',dev),('PyTorch_FP16',fp)]:
        a=reprs[:,ix]
        for kind in ['original_head','ridge']:
            pred=np.full(len(train),np.nan)
            for code in sorted(set(fold)):
                tr=fold!=code;va=~tr
                pred[va]=np.mean([apply(kind,fit(kind,ak[tr],y[tr],cm.weight(train[tr]),s),ak[va]) for s,ak in zip(qm.SEEDS,a)],axis=0)
            m,_=cm.metrics(train,soctype(name,train,pred),pred)
            devscores.append(dict(dataset=name,numerical=numerical,head=kind,soc=m['soc'],soh=m['soh']))
            fitted[(numerical,kind)]=[fit(kind,ak,y,ws,s) for s,ak in zip(qm.SEEDS,a)]
    choices={mode:min([r for r in devscores if r['numerical']==mode],key=lambda r:(max(r['soc'],r['soh']),r['head']))['head'] for mode in ['NASM_Q8','PyTorch_FP16']}
    savej(OUT/(name+'_readout_lock.json'),dict(development=devscores,selections=choices,training_cells=int(train.cell.nunique()),
           labels=int(len(train)),training_ids=train.record.tolist(),test_reuse='historical named panel',source=cm.digest(__file__)))
    import joblib
    joblib.dump({mode:{'head':kind,'models':fitted[mode,kind]} for mode,kind in choices.items()},OUT/(name+'_matched_readouts.joblib'),compress=3)
    physical=forecast(name,model_head(name),d,fp_test)['physical']
    weight=.5 if name=='XJTU' else .25
    out={}
    for mode,z in [('NASM_Q8',test),('PyTorch_FP16',fp_test)]:
        kind=choices[mode];models=fitted[mode,kind]
        h=np.mean([apply(kind,m,x) for m,x in zip(models,z)],axis=0)
        out[mode+'_retrained_Qwen']=h;out[mode+'_retrained_hybrid']=weight*h+(1-weight)*physical
    # Two unlabelled paired numerical snapshots per development cell, same weight per cell.
    pair=np.concatenate([iv[np.unique(np.rint(np.quantile(np.arange(len(iv)),[.25,.75])).astype(int))] for iv in train.groupby('cell').indices.values()])
    dx=(fp[:,ix[pair]]-dev[:,ix[pair]]).mean(axis=1,keepdims=True)
    old=forecast(name,model_head(name),d,test+dx)
    out['NASM_Q8_unlabelled_offset_Qwen']=old['Qwen'];out['NASM_Q8_unlabelled_offset_hybrid']=old['hybrid']
    rows=[];cells=[];preds=d[['cell','record','y_soc','y_soh']].copy()
    for mode,h in out.items():
        sp=soctype(name,d,h)
        m,c=cm.metrics(d,sp,h);rows.append(dict(dataset=name,mode=mode,**m))
        cells.append(c.assign(dataset=name,mode=mode));preds[mode+'_soh']=h;preds[mode+'_soc']=sp
    preds.to_csv(OUT/(name+'_matched_readout_predictions.csv.gz'),index=False)
    return rows,cells,devscores
def main():
    while not (OUT/'transfer_lock.json').exists():time.sleep(6)
    data=panels();info=dict(suite='Q8 readout adaptation and bidirectional native sample efficiency',
       design='eight source labels per cell, or all when fewer; group OOF selection among original readout and a prespecified ridge, frozen mixture ratios; target test seen previously',
       unsupervised='mean activation offset from two development snapshots per cell, no extra labels for the offset',
       cell_draws=24,transfer_protocol=cm.digest(OUT/'transfer_lock.json'),code_sha=cm.digest(__file__))
    lock=OUT/'native_adaptation_protocol.json'
    if lock.exists():assert cm.readj(lock)==info
    else:savej(lock,info)
    while not (OUT/'transfer_complete.json').exists():time.sleep(10)
    inp=Inputs();native=Native(WORK/'battery_build/battery-asm',1);reps={};fps={}
    for n in ['KIT','XJTU']:
        reps[n]=collect(n,data[n]['dev'],inp,native);fps[n]=cached(n,'dev',data[n]['dev'])
        print('NATIVE_TRAIN_READY',n,reps[n].shape,flush=True)
    native.close()
    test={};rows=[];cells=[];ds=[]
    for n in ['KIT','XJTU']:
        v=data[n];test[n]=frozen_test(n,v['test']);fpt=cached(n,'test',v['test'])
        r,c,d=calibrate(n,v,reps[n],fps[n],test[n],fpt);rows+=r;cells+=c;ds+=d
        pd.DataFrame(rows).to_csv(OUT/'matched_readout_scores.csv',index=False)
        pd.concat(cells,ignore_index=True).to_csv(OUT/'matched_readout_cells.csv',index=False)
        pd.DataFrame(ds).to_csv(OUT/'matched_readout_development.csv',index=False)
    rr=[]
    for src in NOM:
        dst=next(n for n in NOM if n!=src)
        matrices=[{'NASM_Q8':x[0]} for x in [reps[src],reps[dst],test[dst]]]
        run_direction(src,dst,data,*matrices,'full',['NASM_Q8'],rr)
    columns=['direction','panel','model','adapter','cells_cal','references','draw','cell','soc','soh']
    raw=pd.DataFrame(rr,columns=columns)
    raw.to_csv(OUT/'native_transfer_cells.csv.gz',index=False)
    # Add the source-matched non-assembly baselines for paired comparisons.
    while not (OUT/'transfer_complete.json').exists():time.sleep(10)
    old=pd.read_csv(OUT/'transfer_cells.csv.gz')
    joint=pd.concat([old,raw],ignore_index=True)
    summary,_=summarize(joint)
    summary[summary.model=='NASM_Q8'].to_csv(OUT/'native_transfer_summary.csv',index=False)
    paired=joint[(joint.panel=='full')&(joint.adapter=='residual_RBF')].copy()
    paired=paired[paired.model!='Qwen_cached'].replace({'model':{'NASM_Q8':'Qwen_cached'}})
    _,delta=summarize(paired)
    delta['comparison']=delta.comparison.str.replace('Qwen_cached','NASM_Q8')
    delta.to_csv(OUT/'native_transfer_differences.csv',index=False)
    savej(OUT/'adapt_complete.json',dict(qa=cm.digest(OUT/'matched_readout_scores.csv'),transfer=cm.digest(OUT/'native_transfer_summary.csv')))
if __name__=='__main__':
    with threadpool_limits(1):main()
