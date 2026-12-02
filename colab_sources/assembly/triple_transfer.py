"""Evaluate the deployed three-pass Q8 head with the same target-reference budgets."""
from pathlib import Path
import json,sys,time
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
import joblib
sys.path.insert(0,'/content/battery_asm_v1/experiment')
from experiment import OUT,cm,qm,NOM,savej
from adapt import frozen_test,apply
from transfer import panels,scores,summarize,DRAWS,TAG
from archive import design as archive_design,B
def load_reps(n,v):
    parts=[];ids=[]
    for p in sorted((OUT/('development_native_'+n)).glob('*.npz')):
        with np.load(p,allow_pickle=False) as z:parts.append(z['z']);ids.extend(z['record'].tolist())
    assert np.array_equal(ids,v['dev'].record)
    return np.concatenate(parts,axis=1),frozen_test(n,v['test'])
def pred_head(kind,x,y,xpred,w,seed):
    mu=np.average(x,axis=0,weights=w);sd=np.maximum(np.sqrt(np.average((x-mu)**2,axis=0,weights=w)),.0005)
    a=np.clip((x-mu)/sd,-8,8);t=np.clip((xpred-mu)/sd,-8,8)
    if kind=='ridge':
        return Ridge(alpha=.02*w.sum()).fit(a,y,sample_weight=w).predict(t)
    rng=np.random.default_rng(seed);count=len(a)
    take=rng.choice(count,size=count,replace=False,p=w/w.sum());centers=a[take]
    dist=np.sum((centers-centers[rng.permutation(count)])**2,axis=1);vals=dist[dist>0]
    if not len(vals):
        dist=pdist(centers,'sqeuclidean');vals=dist[dist>0]
    if not len(vals):return np.broadcast_to(np.average(y,axis=0,weights=w),(len(t),y.shape[1]))
    gamma=1/max(np.median(vals),1e-5)
    kernel=Nystroem(kernel='rbf',gamma=gamma,n_components=count,random_state=seed).fit(centers)
    lin=Ridge(alpha=15.).fit(a,100*y,sample_weight=w)
    reg=Ridge(alpha=.008).fit(kernel.transform(a),100*y,sample_weight=w)
    return (.2*lin.predict(t)+.8*reg.predict(kernel.transform(t)))/100.
def run():
    data=panels();ap=archive_design(data)
    kinds=['original_head','ridge'];labels=['source_residual','target_only']
    lock=dict(code=cm.digest(__file__),seeds=qm.SEEDS,
          purpose='Secondary complete three-pass deployment-head study, added following the initial one-projection learning curves. Heldout panels are retrospective.',
          primary='use the NASM head family selected on source protocol group-validation, predict with the frozen source head plus target residuals; no target test labels for head selection',
          secondary='both fixed ridge and original linear+RBF heads fit on target-only labels, and both fixed residual variants; same training support at each budget',
          numerical='same normalized and clipped features, original linear/RBF mixing, alphas and Nystroem as deployed model. With very small support use off-diagonal training distances if the random pairing yields only zero, and use the support mean if all features coincide.',
          budgets={'early':[0,2,4,8,16],'archive':list(B)},draws=24,transfer_lock=cm.digest(OUT/'transfer_lock.json'),archive_lock=cm.digest(OUT/'archive_lock.json'))
    protocol=OUT/'triple_transfer_lock.json'
    if protocol.exists():assert cm.readj(protocol)==lock
    else:savej(protocol,lock)
    while not all((OUT/f).exists() for f in ['adapt_complete.json','paired_cpu_summary.csv']):time.sleep(8)
    z={n:load_reps(n,v) for n,v in data.items()};raw=[]
    def log(src,dst,scheme,kind,adapter,b,draw,ns,vec):
        d=data[dst]['test']
        for cell,(s,h) in scores(d,vec,dst).items():raw.append((src+'→'+dst,scheme,kind,adapter,ns,b,draw,cell,s,h))
    for src in NOM:
        dst=next(n for n in NOM if n!=src);v=data[dst];dev,test=z[dst]
        initial=joblib.load(OUT/(src+'_matched_readouts.joblib'))['NASM_Q8'];skind=initial['head']
        base_dev=np.mean([apply(skind,m,a) for m,a in zip(initial['models'],dev)],axis=0)
        base_test=np.mean([apply(skind,m,a) for m,a in zip(initial['models'],test)],axis=0)
        y=v['dev'].y_soh.to_numpy();memo={}
        def train_support(kind,indices):
            key=(kind,tuple(sorted(indices)))
            if key not in memo:
                ix=np.array(sorted(indices));vals=np.column_stack((y[ix]-base_dev[ix],y[ix]))
                w=cm.weight(v['dev'].iloc[ix])
                hp=np.mean([pred_head(kind,a[ix],vals,t,w,seed) for a,t,seed in zip(dev,test,qm.SEEDS)],axis=0)
                memo[key]=np.column_stack((base_test+hp[:,0],hp[:,1]))
            return memo[key]
        for scheme in ['early','archive']:
            budgets=[0,2,4,8,16] if scheme=='early' else list(B)
            for b in budgets:
                for draw in DRAWS:
                    if b==0:
                        for kind in kinds:
                            log(src,dst,scheme,kind,'source_residual',b,draw,0,base_test)
                            log(src,dst,scheme,kind,'target_only',b,draw,0,np.ones(len(base_test)))
                        log(src,dst,scheme,'source_selected','source_residual',b,draw,0,base_test)
                        continue
                    if scheme=='early':
                        ns=b//2;ix=[i for cell in v['draws'][draw][:ns] for i in v['cal'][cell]]
                    else:ns=B[b][0];ix=ap[dst][draw][b]
                    for kind in kinds:
                        pred=train_support(kind,ix)
                        for j,ad in enumerate(labels):log(src,dst,scheme,kind,ad,b,draw,ns,pred[:,j])
                        if kind==skind:log(src,dst,scheme,'source_selected','source_residual',b,draw,ns,pred[:,0])
                print('THREE_PASS',src,dst,scheme,b,flush=True)
    cols=['direction','panel','model','adapter','cells_cal','references','draw','cell','soc','soh']
    raw=pd.DataFrame(raw,columns=cols);raw.to_csv(OUT/'triple_transfer_cells.csv.gz',index=False)
    summary,_=summarize(raw);summary.to_csv(OUT/'triple_transfer_summary.csv',index=False)
    while not (OUT/'study_complete.json').exists():time.sleep(8)
    from science import contrasts
    earlywide=pd.read_csv(OUT/'early_wide_cells.csv.gz');arch=pd.read_csv(OUT/'archive_cells.csv.gz')
    early0=pd.read_csv(OUT/'transfer_cells.csv.gz')
    def compare_frame(sc,wide):
        d=raw[(raw.panel==sc)&(raw.model=='source_selected')&(raw.adapter=='source_residual')].copy()
        adapter='residual_RBF' if sc=='early' else 'source_plus_target_ridge'
        d['panel']='full';d['model']='NASM_Q8';d['adapter']=adapter
        physical=wide[(wide.panel=='full')&(wide.model.isin(['Wide_charge','Telemetry']))]
        return pd.concat([d,physical],ignore_index=True)
    # Reuse the paired-budget analysis, with an isolated output location.
    import science
    audit=OUT/'triple_contrast';audit.mkdir(exist_ok=True);orig=science.OUT;science.OUT=audit
    try:contrasts(compare_frame('early',pd.concat([earlywide,early0])),compare_frame('archive',arch))
    finally:science.OUT=orig
    import shutil
    shutil.copyfile(audit/'paired_half_budget.csv',OUT/'triple_half_budget.csv')
    savej(OUT/'triple_complete.json',dict(scores=cm.digest(OUT/'triple_transfer_summary.csv'),comparison=cm.digest(OUT/'triple_half_budget.csv'),primary='source_selected/source_residual'))
if __name__=='__main__':
    with threadpool_limits(1):run()
