"""Cross-protocol transfer at matched target capacity budgets.
The source, support and evaluation record IDs are frozen before scoring.
"""
from pathlib import Path
import hashlib, json, os, sys, time
import numpy as np
import pandas as pd
from scipy.linalg import solve
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer
sys.path.insert(0,str(Path('/content/battery_asm_v1/experiment')))
from experiment import OUT,WORK,NOM,frame,cached,savej,Inputs,soctype
import xjtu_capacity_models as cm
import xjtu_qwen_capacity as qm
TAG=20261130
BUDGETS=[0,1,2,4,8]
DRAWS=list(range(24))
def chrono(d,name):
    return d.cycle.to_numpy() if name=='XJTU' else d.record.str.extract(r'eoc-(\d+)$')[0].astype(int).to_numpy()
def panels():
    data={};plan={}
    for name in NOM:
        dev=frame(name,'dev');test=frame(name,'test')
        assert set(dev.cell).isdisjoint(test.cell)
        groups=dev.groupby('cell',sort=True).indices
        def timeline(frame,ix):
            return ix[np.argsort(chrono(frame,name)[ix],kind='stable')]
        def spread(ix,n=8):
            return ix[np.unique(np.rint(np.linspace(0,len(ix)-1,min(n,len(ix)))).astype(int))]
        source=[];supports={};batch={}
        rank=60 if name=='XJTU' else 4
        for cell,ix in groups.items():
            ix=timeline(dev,ix);source.extend(spread(ix))
            if len(ix)>rank:
                supports[cell]=[int(ix[0]),int(ix[rank])]
                batch[cell]=int(dev.batch.iloc[ix[0]])
        matched=sorted(int(i) for ix in test.groupby('cell',sort=True).indices.values() for i in spread(timeline(test,ix)))
        pool=sorted(set(source).union(i for ix in supports.values() for i in ix))
        lookup={int(i):j for j,i in enumerate(pool)}
        mask=np.array([lookup[int(i)] for i in sorted(source)])
        selected=dev.iloc[pool].reset_index(drop=True)
        cal={cell:[lookup[i] for i in ix] for cell,ix in supports.items()}
        draws={}
        for s in DRAWS:
            rng=np.random.default_rng(TAG+s)
            groupids=sorted(set(batch.values()));rng.shuffle(groupids)
            members={g:list(rng.permutation(sorted(c for c in batch if batch[c]==g))) for g in groupids}
            order=[]
            while len(order)<8:
                for g in groupids:
                    if members[g]:order.append(str(members[g].pop()))
            draws[s]=order[:8]
        data[name]=dict(dev=selected,test=test,source=mask,cal=cal,draws=draws,matched=np.array(matched))
        plan[name]=dict(source_records=selected.record.iloc[mask].tolist(),support_by_cell={c:selected.record.iloc[v].tolist() for c,v in cal.items()},
            target_test_records=test.record.tolist(),matched_test_records=test.record.iloc[matched].tolist(),draws=draws,
            development_physical_cells=int(dev.cell.nunique()),eligible_support_cells=len(supports))
    lock={'design':'historical XJTU and KIT heldout panels, post hoc transfer question; no target test labels used for fitting or choice',
          'target_support_visits':{'XJTU':[1,61],'KIT':[1,5]},'source':'up to eight evenly spaced stored measurements per development cell',
          'target_cells':BUDGETS,'target_measurements':[2*b for b in BUDGETS],'draw_seeds':[TAG+i for i in DRAWS],
          'primary_adapter':'source Ridge then residual RBF calibration with fixed bandwidth and regularization 0.04',
          'equivalence':'below 1 pp on both cell-macro MAE; paired uncertainty for learned representations',
          'projection_seed':qm.SEEDS[0],'panels':plan,'code_sha':cm.digest(__file__)}
    p=OUT/'transfer_lock.json'
    if p.exists():assert json.dumps(cm.readj(p),sort_keys=True)==json.dumps(json.loads(json.dumps(lock)),sort_keys=True)
    else:savej(p,lock)
    return data
def features(d,name):
    parts=qm.numeric_groups(d,qm.groups());raw=np.concatenate(parts,axis=1)
    cols=['c_375_410_q']
    arr=d.reindex(columns=cols).to_numpy(float)/NOM[name]
    partial=np.column_stack((np.nan_to_num(arr,nan=0.),(~np.isfinite(arr)).astype(float)))
    return {'Partial_Ah':partial,'Telemetry':raw}
def token_grid(d):
    g=qm.numeric_groups(d,qm.groups())
    width=max(a.shape[1] for a in g)
    return np.stack([np.pad(x,((0,0),(0,width-x.shape[1]))) for x in g],axis=2)
def cnn_features(source_train,target_parts):
    import torch.nn as nn
    torch.manual_seed(TAG);torch.set_num_threads(1)
    x=torch.from_numpy(token_grid(source_train));y=torch.from_numpy(source_train.y_soh.to_numpy(np.float32))
    w=torch.from_numpy(cm.weight(source_train).astype(np.float32))
    enc=nn.Sequential(nn.Conv1d(x.shape[1],32,3,padding=1),nn.GELU(),nn.Conv1d(32,24,3,padding=1),nn.GELU(),nn.Flatten(),nn.Linear(24*7,48),nn.GELU())
    head=nn.Linear(48,1);pars=[*enc.parameters(),*head.parameters()]
    optim=torch.optim.AdamW(pars,lr=.001,weight_decay=.001)
    rng=np.random.default_rng(TAG)
    for epoch in range(80):
        for ids in np.array_split(rng.permutation(len(x)),max(1,(len(x)+63)//64)):
            pred=head(enc(x[ids])).squeeze(1)
            loss=((pred-y[ids]).square()*w[ids]).mean();optim.zero_grad();loss.backward();optim.step()
    with torch.inference_mode():
        return [enc(torch.from_numpy(token_grid(d))).numpy() for d in target_parts]
def fixed_pair(data,kind):
    """Same CPU numerical precision, adapter seed, heads, source/support/test IDs."""
    torch.manual_seed(TAG);torch.set_num_threads(1)
    hf=Path((WORK/'hf_path.txt').read_text());cfg=AutoConfig.from_pretrained(hf,local_files_only=True)
    if kind=='Pretrained':
        net=AutoModel.from_pretrained(hf,local_files_only=True,dtype=torch.float32,attn_implementation='sdpa')
    else:
        net=AutoModel.from_config(cfg,attn_implementation='sdpa',dtype=torch.float32)
    net.eval()
    tok=AutoTokenizer.from_pretrained(hf,local_files_only=True)
    ids=[tok.encode(v,add_special_tokens=False)[-1] for v in [*qm.groups(),'capacity']]
    ing=Inputs();ing.tokens=net.get_input_embeddings()(torch.tensor(ids)).detach().float().numpy()
    ret={};threads=torch.get_num_threads()
    for n,v in data.items():
        ret[n]={}
        for part,rows in [('dev',v['dev']),('test',v['test'].iloc[v['matched']])]:
            ids=rows.record.to_numpy(dtype=str); folder=OUT/'transfer_cache';folder.mkdir(exist_ok=True)
            path=folder/f'{kind}_{n}_{part}.npz'
            if path.exists():
                with np.load(path,allow_pickle=False) as f:
                    assert np.array_equal(f['record'],ids) and str(f['code_sha'])==cm.digest(__file__);ret[n][part]=f['z']
                continue
            z=[]
            with torch.inference_mode():
                for i in range(0,len(rows),16):
                    sub=rows.iloc[i:i+16]
                    # Identical FP16 input rounding for the two FP32 CPU encoders.
                    tokens=torch.from_numpy(ing.input(sub,0))
                    result=net(inputs_embeds=tokens,output_hidden_states=True,use_cache=False)
                    last=result.last_hidden_state.float()
                    vecs=[last[:,-1],last[:,:-1].mean(1),result.hidden_states[14][:,-1].float()]
                    compressed=[torch.nn.functional.layer_norm(a,(1024,))@torch.from_numpy(m) for a,m in zip(vecs,ing.params[0][1])]
                    z.append(torch.cat(compressed,1).numpy())
                    if i%128==0: print('CONTROL',kind,n,part,i,len(rows),flush=True)
            z=np.concatenate(z);assert z.shape==(len(rows),432) and np.isfinite(z).all()
            with path.with_suffix('.partial').open('wb') as f:np.savez_compressed(f,z=z,record=ids,code_sha=cm.digest(__file__))
            path.with_suffix('.partial').replace(path);ret[n][part]=z
    return ret
def scale_train(x,weights):
    mu=np.average(x,axis=0,weights=weights);sd=np.sqrt(np.average((x-mu)**2,axis=0,weights=weights))
    return mu,np.maximum(sd,.001)
def scores(d,h,name):
    sp=soctype(name,d,h);se=100*np.abs(sp-d.y_soc.to_numpy());he=100*np.abs(h-d.y_soh.to_numpy())
    return {c:(float(se[ix].mean()),float(he[ix].mean())) for c,ix in d.groupby('cell').indices.items()}
def calc_k(a,b):
    from scipy.spatial.distance import cdist
    return np.exp(-cdist(a,b,'sqeuclidean')/(2*a.shape[1]))
def run_direction(name,dst,data,emb_train,emb_dev,emb_test,panel,models,rows):
    src=data[name];tar=data[dst];sidx=src['source'];training=src['dev'].iloc[sidx]
    test=tar['test'] if panel=='full' else tar['test'].iloc[tar['matched']].reset_index(drop=True)
    tr_y=training.y_soh.to_numpy();w=cm.weight(training)
    dev_y=tar['dev'].y_soh.to_numpy()
    def append(method,adapter,b,draw,h):
        for c,(soc,soh) in scores(test,h,dst).items():
            rows.append((name+'→'+dst,panel,method,adapter,b,2*b,draw,c,soc,soh))
    for method in models:
        a=emb_train[method][sidx].astype(float);b=emb_dev[method].astype(float);c=emb_test[method].astype(float)
        mu,sd=scale_train(a,w)
        a,b,c=[np.clip((v-mu)/sd,-8,8) for v in [a,b,c]]
        model=Ridge(alpha=.01*w.sum()).fit(a,tr_y,sample_weight=w)
        base_dev=model.predict(b);base_test=model.predict(c)
        # Support geometry comes from the same source-fitted representation for every draw.
        kdev=calc_k(b,b);ktest=calc_k(c,b)
        for draw in DRAWS:
            order=tar['draws'][draw]
            for count in BUDGETS:
                if count==0:
                    append(method,'residual_RBF',count,draw,base_test);append(method,'affine',count,draw,base_test)
                    if method in ['Partial_Ah','Telemetry']:append(method,'target_only',count,draw,np.ones(len(c)))
                    continue
                support=np.array([i for cell in order[:count] for i in tar['cal'][cell]])
                y=dev_y[support];p=base_dev[support];r=y-p;dp=p-p.mean()
                slope=(dp@(r-r.mean()))/(dp@dp+2*.02**2)
                affine=base_test+r.mean()+slope*(base_test-p.mean())
                kernel=kdev[np.ix_(support,support)]+.04*np.eye(len(y))
                def local(values):
                    offset=values.mean()
                    return offset+ktest[:,support]@solve(kernel,values-offset,assume_a='pos')
                append(method,'residual_RBF',count,draw,base_test+local(r));append(method,'affine',count,draw,affine)
                if method in ['Partial_Ah','Telemetry']:
                    if method=='Partial_Ah':
                        raw=Ridge(alpha=.01).fit(b[support],y).predict(c)
                    else:raw=local(y)
                    append(method,'target_only',count,draw,raw)
def summarize(sc):
    def estimates(m):
        rng=np.random.default_rng(TAG);a=m.to_numpy();ns,nc=a.shape
        ii=rng.integers(0,ns,(1000,ns));jj=rng.integers(0,nc,(1000,nc))
        boots=a[ii[:,:,None],jj[:,None,:]].mean((1,2))
        return float(a.mean()),float(np.quantile(boots,.025)),float(np.quantile(boots,.975))
    out=[];delta=[]
    keys=['direction','panel','model','adapter','cells_cal','references']
    for key,g in sc.groupby(keys):
        row=dict(zip(keys,key))
        for target in ['soc','soh']:
            pivot=g.pivot(index='draw',columns='cell',values=target)
            mean,lo,hi=estimates(pivot)
            row.update({target:mean,target+'_lo':lo,target+'_hi':hi})
        out.append(row)
    for key,g in sc[sc.adapter=='residual_RBF'].groupby(['direction','panel','references']):
        pre='Pretrained' if key[1]=='matched' else 'Qwen_cached'
        for other in ['Random','Telemetry','Partial_Ah','CNN']:
            if pre not in g.model.values or other not in g.model.values:continue
            row=dict(direction=key[0],panel=key[1],references=key[2],comparison=pre+' minus '+other)
            for target in ['soc','soh']:
                p=g.pivot(index=['draw','cell'],columns='model',values=target)
                mean,lo,hi=estimates((p[pre]-p[other]).unstack('cell'))
                row.update({target:mean,target+'_lo':lo,target+'_hi':hi})
            delta.append(row)
    return pd.DataFrame(out),pd.DataFrame(delta)
def main():
    torch.set_num_threads(1)
    data=panels();rows=[]
    common={}
    for n,v in data.items():
        common[n]={}
        for part in ['dev','test']:
            d=v[part];fx=features(d,n)
            fx['Qwen_cached']=cached(n,part,d)[0]
            common[n][part]=fx
    for src in NOM:
        dst=next(n for n in NOM if n!=src);s,t=data[src],data[dst]
        inputs=[s['dev'],t['dev'],t['test']]
        cv=cnn_features(s['dev'].iloc[s['source']],inputs)
        ft=[dict(common[n][part],CNN=z) for (n,part),z in zip([(src,'dev'),(dst,'dev'),(dst,'test')],cv)]
        run_direction(src,dst,data,*ft,'full',list(ft[0]),rows)
        print('TRANSFER_FULL',src,dst,len(rows),flush=True)
        s['cnn_target']=cv
    columns=['direction','panel','model','adapter','cells_cal','references','draw','cell','soc','soh']
    def write_results():
        sc=pd.DataFrame(rows,columns=columns)
        sc.to_csv(OUT/'transfer_cells.csv.gz',index=False)
        z,delta=summarize(sc);z.to_csv(OUT/'transfer_summary.csv',index=False);delta.to_csv(OUT/'transfer_differences.csv',index=False)
    write_results()
    paired={m:fixed_pair(data,m) for m in ['Random','Pretrained']}
    for src in NOM:
        dst=next(n for n in NOM if n!=src);v=data[dst]
        portions=[(src,'dev'),(dst,'dev'),(dst,'test')];features_by=[]
        for i,(n,part) in enumerate(portions):
            ix=v['matched'] if part=='test' else slice(None)
            f={key:a[ix] for key,a in common[n][part].items() if key!='Qwen_cached'}
            f.update({m:paired[m][n][part] for m in paired});f['CNN']=data[src]['cnn_target'][i][ix]
            features_by.append(f)
        run_direction(src,dst,data,*features_by,'matched',list(features_by[0]),rows)
        print('TRANSFER_MATCHED',src,dst,len(rows),flush=True)
    write_results()
    savej(OUT/'transfer_complete.json',dict(code=cm.digest(__file__),lock=cm.digest(OUT/'transfer_lock.json'),
          scores=cm.digest(OUT/'transfer_summary.csv'),differences=cm.digest(OUT/'transfer_differences.csv')))
if __name__=='__main__':
    with threadpool_limits(1):main()
