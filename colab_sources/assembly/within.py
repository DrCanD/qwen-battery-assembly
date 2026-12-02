"""Leave an entire experimental group out within each battery data set."""
from pathlib import Path
import sys,time,json
OUT=Path('/content/drive/MyDrive/Research/Qwen_Batarya_SoC_SoH/runs/ASM_Qwen_SoC_SoH_v1')
import numpy as np
import pandas as pd
from scipy.linalg import solve
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
sys.path.insert(0,'/content/battery_asm_v1/experiment')
from experiment import cm,qm,kit,savej
from transfer import panels,features,calc_k,scale_train,scores,chrono,DRAWS,TAG
from archive import repr_native
def make_plan(data):
    target={};manifest={}
    for n,v in data.items():
        d=v['dev'];sidx=v['source'];srcrows=d.iloc[sidx]
        time_order=chrono(d,n)
        info={};target[n]={}
        for batch in sorted(v['test'].batch.unique()):
            test_idx=np.flatnonzero(v['test'].batch.to_numpy()==batch)
            pool={}
            for c,ix0 in srcrows.groupby('cell').indices.items():
                ix=sidx[ix0]
                if int(d.batch.iloc[ix[0]])!=batch or c not in v['cal'] or len(ix)<8:continue
                ix=ix[np.argsort(time_order[ix],kind='stable')]
                pool[c]={'early':v['cal'][c],'archive':ix[[1,6]].tolist()}
            train=sidx[srcrows.batch.to_numpy()!=batch]
            assert not (set(d.cell.iloc[train])&set(v['test'].cell.iloc[test_idx]))
            choices={}
            if len(pool)>=2:
                for s in DRAWS:
                    order=np.random.default_rng(TAG+int(batch)*100+s).permutation(sorted(pool))
                    choices[s]={k:{ac:[int(j) for c in order[:k] for j in pool[c][ac]] for ac in ['early','archive']} for k in [1,2]}
            target[n][int(batch)]=(train,test_idx,choices)
            info[str(batch)]={'source_records':d.record.iloc[train].tolist(),'target_test_cells':v['test'].cell.iloc[test_idx].unique().tolist(),
                'eligible_calibration_cells':sorted(pool),'included_for_zero_two_four':bool(choices),
                'support_records':{c:{a:d.record.iloc[ix].tolist() for a,ix in dd.items()} for c,dd in pool.items()}}
        manifest[n]=info
    lock={'assessment':'within-family leave-one-entire-batch-out, source training excludes every cell in that testing protocol group',
          'scores':'zero-shot all groups; 0/2/4 target references on the common subset with at least two eligible support cells',
          'target':'original test cells; early and archived schedules identical to cross-data experiment; fixed 24 draw seeds',
          'methods':'single projection from frozen NASM Qwen, common telemetry, partial charge, wide-charge target-only ridge; matched FP32 pretrained versus random on fixed 135-record panel',
          'script':cm.digest(__file__),'groups':manifest}
    p=OUT/'within_protocol_lock.json'
    if p.exists():assert cm.readj(p)['script']==lock['script']
    else:savej(p,lock)
    return target
def main():
    data=panels();design=make_plan(data)
    while not all((OUT/f).exists() for f in ['adapt_complete.json','paired_cpu_summary.csv']):time.sleep(10)
    allrows=[]
    for n,v in data.items():
        dev=v['dev'];test=v['test'];mx=v['matched'];native,ntest=repr_native(n,test)
        devf=dict(features(dev,n),NASM_Q8=native);testf=dict(features(test,n),NASM_Q8=ntest)
        for m in ['Pretrained','Random']:
            with np.load(OUT/'transfer_cache'/f'{m}_{n}_dev.npz',allow_pickle=False) as f:
                assert np.array_equal(f['record'],dev.record);devf[m]=f['z']
            with np.load(OUT/'transfer_cache'/f'{m}_{n}_test.npz',allow_pickle=False) as f:
                assert np.array_equal(f['record'],test.record.iloc[mx]);testf[m]=f['z']
        for batch,(ix,tx,choices) in design[n].items():
            y=dev.y_soh.to_numpy();w=cm.weight(dev.iloc[ix]);fields=kit.getcols(dev,'wide_partial') if n=='KIT' else [f for f in [*qm.groups()['charge'],*qm.groups()['taper']] if f.endswith('_q')]
            def append(panel,scheme,method,references,draw,sub,h):
                for cell,(s,e) in scores(sub,h,n).items():
                    allrows.append((n,batch,panel,scheme,method,references,draw,cell,s,e))
            for m in ['Partial_Ah','Telemetry','NASM_Q8','Pretrained','Random']:
                panel='matched' if m in ['Pretrained','Random'] else 'full'
                if panel=='full':
                    sub=test.iloc[tx].reset_index(drop=True);x=testf[m][tx]
                else:
                    where=np.flatnonzero(np.isin(mx,tx));sub=test.iloc[mx[where]].reset_index(drop=True);x=testf[m][where]
                a=devf[m][ix];mu,sd=scale_train(a,w)
                a,b,x=[np.clip((z-mu)/sd,-8,8) for z in [a,devf[m],x]]
                head=Ridge(alpha=.01*w.sum()).fit(a,y[ix],sample_weight=w);base=head.predict(x);bh=head.predict(b)
                kk=calc_k(b,b);kt=calc_k(x,b)
                append(panel,'zero_all',m,0,0,sub,base)
                if not choices:continue
                for draw in DRAWS:
                    for scheme in ['early','archive']:
                        append(panel,scheme,m,0,draw,sub,base)
                        for k in [1,2]:
                            ids=choices[draw][k][scheme]
                            residual=y[ids]-bh[ids];mean=residual.mean()
                            normal=kk[np.ix_(ids,ids)]+.04*np.eye(len(ids))
                            h=base+mean+kt[:,ids]@solve(normal,residual-mean,assume_a='pos')
                            append(panel,scheme,m,2*k,draw,sub,h)
            if choices:
                sub=test.iloc[tx].reset_index(drop=True)
                for draw in DRAWS:
                    for sc in ['early','archive']:
                        append('full',sc,'Wide_charge',0,draw,sub,np.ones(len(sub)))
                        for k in [1,2]:
                            dd=dev.iloc[choices[draw][k][sc]];prep=kit.scale_fit(dd,fields)
                            if prep is None:h=np.full(len(sub),dd.y_soh.mean())
                            else:h=Ridge(alpha=.01).fit(kit.transform(dd,prep),dd.y_soh).predict(kit.transform(sub,prep))
                            append('full',sc,'Wide_charge',2*k,draw,sub,h)
        print('WITHIN_FAMILY',n,len(allrows),flush=True)
    cols=['dataset','batch','panel','schedule','model','references','draw','cell','soc','soh']
    raw=pd.DataFrame(allrows,columns=cols);raw.to_csv(OUT/'within_protocol_cells.csv.gz',index=False)
    keys=['dataset','panel','schedule','model','references'];rows=[]
    def means(g,target):
        pv=g.groupby(['draw','batch'])[target].mean().unstack();a=pv.to_numpy()
        ns,ng=a.shape;rng=np.random.default_rng(TAG);ii=rng.integers(ns,size=(1000,ns));jj=rng.integers(ng,size=(1000,ng))
        bs=a[ii[:,:,None],jj[:,None,:]].mean((1,2))
        return a.mean(),np.quantile(bs,.025),np.quantile(bs,.975)
    for key,g in raw.groupby(keys):
        row=dict(zip(keys,key),protocols=g.batch.nunique(),cells=g.cell.nunique())
        for t in ['soc','soh']:row[t],row[t+'_lo'],row[t+'_hi']=means(g,t)
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT/'within_protocol_summary.csv',index=False)
    savej(OUT/'within_complete.json',dict(summary=cm.digest(OUT/'within_protocol_summary.csv'),lock=cm.digest(OUT/'within_protocol_lock.json'),
       condition_groups={n:len(d) for n,d in design.items()}))
if __name__=='__main__':
    with threadpool_limits(1):main()
