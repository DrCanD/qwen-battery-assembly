"""Secondary label-budget study on completed, unlabelled target histories."""
from pathlib import Path
import sys,time
import numpy as np
import pandas as pd
from scipy.linalg import solve
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
sys.path.insert(0,'/content/battery_asm_v1/experiment')
from experiment import OUT,NOM,cm,qm,kit,savej
from adapt import frozen_test
from transfer import panels,chrono,features,scores,scale_train,summarize,TAG,DRAWS
B={2:(1,[1,6]),4:(2,[1,6]),8:(4,[1,6]),16:(8,[1,6]),32:(8,[0,1,6,7]),64:(8,list(range(8))),128:(16,list(range(8)))}
def design(data):
    plans={};log={}
    for n,v in data.items():
        dev=v['dev']; allsrc=dev.iloc[v['source']]
        times=chrono(dev,n);by={}
        for cell,indices in allsrc.groupby('cell').indices.items():
            actual=v['source'][indices]
            if len(actual)==8 and cell in v['cal']:
                by[cell]=actual[np.argsort(times[actual],kind='stable')]
        assert len(by)>=16
        group={c:int(dev.batch.iloc[ix[0]]) for c,ix in by.items()}; selections={}
        for s in DRAWS:
            rng=np.random.default_rng(TAG+s);strata=sorted(set(group.values()));rng.shuffle(strata)
            pools={g:list(rng.permutation(sorted(c for c in by if group[c]==g))) for g in strata}
            order=[]
            while len(order)<16:
                for g in strata:
                    if pools[g]:order.append(str(pools[g].pop()))
            selections[s]={k:np.array([int(i) for c in order[:nc] for i in by[c][visits]]) for k,(nc,visits) in B.items()}
        plans[n]=selections;log[n]={'eligible_cells':len(by),'draws':{s:{k:dev.record.iloc[ix].tolist() for k,ix in row.items()} for s,row in selections.items()}}
    p=OUT/'archive_lock.json';policy={'interpretation':'secondary retrospective sampling of completed unlabelled target histories; plant commissioning from first two visits is separately evaluated',
        'source':'same up to eight source observations per development cell as transfer_lock','positions':'two of eight at 1/7 and 6/7, add endpoints, then all eight, then more cells',
        'budgets':{k:{'cells':nc,'zero_based_eight_positions':visits} for k,(nc,visits) in B.items()},
        'target_only':'cell-independent ridge in source-scaled coordinates, no source target labels for head; adjunct wide partial Ah ridge fit on target support only',
        'choice':'both adapter variants reported on all budgets, no test-driven parameter selection','code':cm.digest(__file__),'plans':log}
    if p.exists():assert cm.readj(p)['code']==policy['code']
    else:savej(p,policy)
    return plans
def repr_native(n,dtest):
    files=sorted((OUT/('development_native_'+n)).glob('*.npz'))
    out=[]
    for p in files:
        with np.load(p,allow_pickle=False) as z:out.append(z['z'][0])
    return np.concatenate(out),frozen_test(n,dtest)[0]
def head_source(a,w,y,b,c):
    mu,sd=scale_train(a,w);a,b,c=[np.clip((m-mu)/sd,-8,8) for m in [a,b,c]]
    model=Ridge(alpha=.01*w.sum()).fit(a,y,sample_weight=w)
    return b,c,model.predict(b),model.predict(c)
def run():
    data=panels();plans=design(data)
    while not (OUT/'paired_cpu_summary.csv').exists():time.sleep(10)
    rep={};controls={}
    for n,v in data.items():
        native_dev,native_test=repr_native(n,v['test'])
        rep[n]={'dev':dict(features(v['dev'],n),NASM_Q8=native_dev),'test':dict(features(v['test'],n),NASM_Q8=native_test)}
        assert len(native_dev)==len(v['dev'])
        controls[n]={}
        for part in ['dev','test']:
            controls[n][part]={}
            for m in ['Pretrained','Random']:
                with np.load(OUT/'transfer_cache'/f'{m}_{n}_{part}.npz',allow_pickle=False) as z:
                    want=v[part].record.to_numpy() if part=='dev' else v['test'].record.iloc[v['matched']].to_numpy()
                    assert np.array_equal(z['record'],want)
                    controls[n][part][m]=z['z']
    cols=['direction','panel','model','adapter','cells_cal','references','draw','cell','soc','soh'];rows=[]
    for src in NOM:
        dst=next(k for k in NOM if k!=src);s,t=data[src],data[dst];sidx=s['source'];dsource=s['dev'].iloc[sidx]
        train_y=dsource.y_soh.to_numpy();w=cm.weight(dsource);dy=t['dev'].y_soh.to_numpy()
        def append(panel,m,ad,b,draw,dt,h):
            for cell,(soh_soc,soh) in scores(dt,h,dst).items():rows.append((src+'→'+dst,panel,m,ad,B[b][0],b,draw,cell,soh_soc,soh))
        for panel in ['full','matched']:
            dt=t['test'] if panel=='full' else t['test'].iloc[t['matched']].reset_index(drop=True)
            methods=(list(rep[src]['dev']) if panel=='full' else ['Pretrained','Random'])
            if panel=='full':
                fields=(kit.getcols(t['dev'],'wide_partial') if dst=='KIT' else [f for f in [*qm.groups()['charge'],*qm.groups()['taper']] if f.endswith('_q')])
                for sdraw in DRAWS:
                    for b,ii in plans[dst][sdraw].items():
                        support=t['dev'].iloc[ii]
                        with np.errstate(all='ignore'):
                            prep=kit.scale_fit(support,fields)
                        if prep is None: hp=np.full(len(dt),dy[ii].mean())
                        else:
                            fit=Ridge(alpha=.01).fit(kit.transform(support,prep),dy[ii])
                            hp=fit.predict(kit.transform(dt,prep))
                        append(panel,'Wide_charge','target_protocol_ridge',b,sdraw,dt,hp)
            for m in methods:
                source=rep if panel=='full' else controls
                a=source[src]['dev'][m][sidx].astype(float);b0=source[dst]['dev'][m].astype(float);c0=source[dst]['test'][m].astype(float)
                bmat,cmat,pd_,pt=head_source(a,w,train_y,b0,c0)
                # Source-only normalization is shared by both target adapters. Center on support via an unpenalized intercept.
                gram=(bmat@bmat.T)/bmat.shape[1];test_gram=(cmat@bmat.T)/bmat.shape[1]
                for sdraw in DRAWS:
                    for b,ii in plans[dst][sdraw].items():
                        kk=gram[np.ix_(ii,ii)];kt=test_gram[:,ii];meanrow=kk.mean(0);grand=kk.mean()
                        centered=kk-meanrow[None,:]-meanrow[:,None]+grand
                        cross=kt-meanrow[None,:]-kt.mean(1)[:,None]+grand
                        A=centered+(.01*len(ii))*np.eye(len(ii))
                        target=dy[ii]
                        rhs=np.column_stack((target,target-pd_[ii]));avg=rhs.mean(0)
                        adapted=avg+cross@solve(A,rhs-avg,assume_a='pos')
                        append(panel,m,'target_ridge',b,sdraw,dt,adapted[:,0])
                        append(panel,m,'source_plus_target_ridge',b,sdraw,dt,pt+adapted[:,1])
            print('ARCHIVE',src,dst,panel,len(rows),flush=True)
    raw=pd.DataFrame(rows,columns=cols)
    raw.to_csv(OUT/'archive_cells.csv.gz',index=False)
    z,_=summarize(raw);z.to_csv(OUT/'archive_summary.csv',index=False)
    paired=[]
    from transfer import TAG as bootseed
    for (direction,panel,adapter,refs),g in raw.groupby(['direction','panel','adapter','references']):
        anchor='NASM_Q8' if panel=='full' else 'Pretrained'
        comparators=['Telemetry','Partial_Ah'] if panel=='full' else ['Random']
        if anchor not in g.model.values:continue
        for alt in comparators:
            if alt not in g.model.values:continue
            row=dict(direction=direction,panel=panel,adapter=adapter,references=refs,comparison=anchor+' minus '+alt)
            for metric in ['soc','soh']:
                pv=g.pivot(index=['draw','cell'],columns='model',values=metric)
                a=(pv[anchor]-pv[alt]).unstack().to_numpy();rs=np.random.default_rng(bootseed)
                ns,nc=a.shape;ii=rs.integers(ns,size=(1000,ns));jj=rs.integers(nc,size=(1000,nc))
                sims=a[ii[:,:,None],jj[:,None,:]].mean((1,2))
                row.update({metric:a.mean(),metric+'_lo':np.quantile(sims,.025),metric+'_hi':np.quantile(sims,.975)})
            paired.append(row)
    pd.DataFrame(paired).to_csv(OUT/'archive_differences.csv',index=False)
    savej(OUT/'archive_complete.json',dict(scores=cm.digest(OUT/'archive_summary.csv'),differences=cm.digest(OUT/'archive_differences.csv')))
if __name__=='__main__':
    with threadpool_limits(1):run()
