"""Fixed Qwen numeric encoder and cell-disjoint capacity readouts."""
import argparse
import hashlib
import importlib.util
import json
import tempfile
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import Ridge
from transformers import AutoModel, AutoTokenizer


def module(path):
    spec=importlib.util.spec_from_file_location('capacity_models',path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


GOAL=Path('/content/drive/MyDrive/Research/Qwen_Batarya_SoC_SoH/runs/XJTU_iki_hedef_bir_puan_v1')
MODEL='Qwen/Qwen3-0.6B'
REV='c1899de289a04d12100db370d81485cdf75e47ca'
SEEDS=[261129,261130,261131]


def groups():
    levels=[355,365,370,375,380,385,390,395,400,405,410,415,418]
    ranges=list(zip(levels[:-1],levels[1:]))+[(365,395),(370,405),(375,410),(380,415),(385,418)]
    cv=[(200,100),(150,50),(100,50),(75,35),(50,25),(35,18),(25,15),(100,18)]
    times=[0,1,3,5,10,20,30,45,60,90,120,150,180,210,240,270,300]
    return {
        'charge':[f'c_{a}_{b}_q' for a,b in ranges],
        'time':[f'c_{a}_{b}_s' for a,b in ranges],
        'taper':[f'c_cv_{a}_{b}_{s}' for a,b in cv for s in ['s','q']],
        'rest':['c_available','c_cc_a','c_final_v','c_final_i','c_final_temp','c_rest_v0',
                'c_rest_end_v','c_rest_s']+[f'c_rest_v{t}' for t in [10,30,60,120,300]],
        'voltage':[f'p_v{t}' for t in times]+['p_dv10_300','p_dv60_300'],
        'current':[f'p_i{t}' for t in times]+[f'p_q{t}' for t in [0,60,180,300]],
        'temperature':[f'p_temp{t}' for t in [0,60,180,300]],
    }


def units(x,name):
    if name=='c_available': return x
    if 'temp' in name: return (x-25)/10.
    if 'dv' in name: return (x-.08)/.09
    if name.startswith('p_v'): return (x-4.05)/.15
    if name=='c_final_v' or 'c_rest_v' in name or name=='c_rest_end_v': return (x-4.17)/.05
    if name=='c_final_i': return (x-.1)/.04
    if name.startswith('p_i') or name=='c_cc_a': return (x-2.)/2.
    if name.startswith('p_q'): return x/.17
    if name.endswith('_q'): return np.arcsinh(x/.10)-1.
    if name.endswith('_s'): return np.log1p(np.maximum(x,0)/90.)-1.3
    raise KeyError(name)


def numeric_groups(d,fields):
    result=[]
    for cols in fields.values():
        x=d.reindex(columns=cols).to_numpy(dtype=np.float32)
        missing=~np.isfinite(x)
        z=np.column_stack([units(x[:,j],c) for j,c in enumerate(cols)])
        z=np.where(missing,0,np.clip(z,-7,7))
        result.append(np.column_stack([z,missing.astype(np.float32)]).astype(np.float32))
    return result


class Encoder:
    def __init__(self):
        torch.set_num_threads(1)
        self.net=AutoModel.from_pretrained(MODEL,revision=REV,dtype=torch.float16,
                                           attn_implementation='sdpa').eval().to('cuda')
        tok=AutoTokenizer.from_pretrained(MODEL,revision=REV)
        self.fields=groups()
        keys=list(self.fields)+['capacity']
        ids=torch.tensor([tok.encode(k,add_special_tokens=False)[-1] for k in keys],device='cuda')
        self.tokens=self.net.get_input_embeddings()(ids).detach().float()
        h=self.net.config.hidden_size
        self.params=[]
        for seed in SEEDS:
            rng=np.random.default_rng(seed)
            def mat(n,m,scale):
                a=rng.standard_normal((n,m),dtype=np.float32)*(scale/np.sqrt(n))
                return torch.tensor(a,device='cuda',dtype=torch.float32)
            project=[mat(2*len(cols),h,.035) for cols in self.fields.values()]
            read=[mat(h,144,1.) for _ in range(3)]
            self.params.append((project,read))

    @torch.inference_mode()
    def encode(self,d):
        data=numeric_groups(d,self.fields)
        outputs=[]
        for project,read in self.params:
            rows=[]
            for start in range(0,len(d),96):
                g=[torch.tensor(a[start:start+96],device='cuda') for a in data]
                chunks=[self.tokens[k]+torch.matmul(x,project[k]) for k,x in enumerate(g)]
                chunks.append(self.tokens[-1].expand(len(g[0]),-1))
                tokens=torch.stack(chunks,dim=1).to(self.net.dtype)
                h=self.net(inputs_embeds=tokens,use_cache=False,output_hidden_states=True)
                v=[h.last_hidden_state[:,-1].float(),h.last_hidden_state[:,:-1].float().mean(dim=1),
                   h.hidden_states[len(h.hidden_states)//2][:,-1].float()]
                # Fixed random linear compression acts on Qwen hidden states only.
                cols=[torch.matmul(torch.nn.functional.layer_norm(a,(a.shape[-1],)),m)
                      for a,m in zip(v,read)]
                rows.append(torch.cat(cols,dim=1).cpu().numpy())
            outputs.append(np.vstack(rows))
        return np.stack(outputs).astype(np.float32)


def embed(args,cm):
    split=args.split
    if split=='test' and not (GOAL/'model_lock.json').exists():
        raise ValueError('Frozen development lock required')
    manifest=cm.readj(Path('/content/drive/MyDrive/Research/AKIDA_All_Datasets_20261026/final_evaluation_v1/bundles/XJTU_soc/manifest.json'))
    ids=manifest['counts']['development_cells' if split=='dev' else 'heldout_cells']
    src=GOAL/f'features_{split}'; out=GOAL/f'qwen_{split}'; out.mkdir(exist_ok=True)
    ident=cm.digest(__file__)
    encoder=None; done=set()
    while len(done)<len(ids):
        progressed=False
        for c in sorted(set(ids)-done):
            p=src/(c+'.csv.gz'); audit=src/(c+'.json'); dst=out/(c+'.npz'); rec=out/(c+'.json')
            if not audit.exists() or not p.exists(): continue
            expected=cm.readj(audit)['table_sha256']
            identity={'code':ident,'revision':REV,'input':expected,'seeds':SEEDS}
            if dst.exists() and rec.exists() and cm.readj(rec).get('identity')==identity and cm.digest(dst)==cm.readj(rec)['sha']:
                done.add(c);continue
            assert cm.digest(p)==expected
            if encoder is None: encoder=Encoder()
            frame=pd.read_csv(p); vals=encoder.encode(frame)
            assert np.isfinite(vals).all() and vals.shape[1]==len(frame)
            with tempfile.NamedTemporaryFile(dir=out,delete=False) as tmp:
                np.savez_compressed(tmp,hidden=vals,record=frame.record.to_numpy(dtype=str)); tmp=Path(tmp.name)
            tmp.replace(dst)
            cm.savej(rec,{'identity':identity,'sha':cm.digest(dst),'records':len(frame)})
            done.add(c);progressed=True
            print('QWEN_EMBED',len(done),len(ids),c,len(frame),flush=True)
        if len(done)<len(ids) and not progressed: time.sleep(6)
    cm.savej(out/'complete.json',{'cells':sorted(done),'model':MODEL,'revision':REV,'seeds':SEEDS})


def assembled(split,d):
    blob=[]
    for c,part in d.groupby('cell',sort=True):
        with np.load(GOAL/f'qwen_{split}'/(c+'.npz'),allow_pickle=False) as f:
            order=pd.Index(f['record']).get_indexer(part.record)
            assert (order>=0).all()
            blob.append(f['hidden'][:,order,:])
    assert np.array_equal(d.cell,d.cell.sort_values(kind='stable'))
    return np.concatenate(blob,axis=1)


def fit_readout(x,y,w,seed):
    mu=np.average(x,weights=w,axis=0)
    sd=np.maximum(np.sqrt(np.average((x-mu)**2,axis=0,weights=w)),.0005)
    a=np.clip((x-mu)/sd,-8,8)
    rng=np.random.default_rng(seed)
    k=min(1600,len(y))
    centers=a[rng.choice(len(y),size=k,replace=False,p=w/w.sum())]
    dist=np.sum((centers-centers[rng.permutation(k)])**2,axis=1)
    gamma=1/max(np.median(dist[dist>0]),1.e-5)
    phi=Nystroem(kernel='rbf',gamma=gamma,n_components=min(640,k),random_state=seed).fit(centers)
    lin=Ridge(alpha=15).fit(a,100*y,sample_weight=w)
    reg=Ridge(alpha=.008).fit(phi.transform(a),100*y,sample_weight=w)
    return mu,sd,phi,lin,reg


def predict_readout(m,x):
    mu,sd,phi,lin,reg=m
    a=np.clip((x-mu)/sd,-8,8)
    return (.20*lin.predict(a)+.80*reg.predict(phi.transform(a)))/100


def dev(cm):
    while not (GOAL/'qwen_dev/complete.json').exists() or not (GOAL/'features_dev/audit.json').exists():
        time.sleep(6)
    d=cm.table('dev'); z=assembled('dev',d); fold=d.cell.map(cm.dev_folds(d)).to_numpy()
    pred=np.zeros((len(SEEDS),len(d)))
    for f in range(5):
        va=fold==f
        for k,seed in enumerate(SEEDS):
            m=fit_readout(z[k,~va],d.y_soh.to_numpy()[~va],cm.weight(d[~va]),seed)
            pred[k,va]=predict_readout(m,z[k,va])
        h=pred[:,va].mean(axis=0)
        print('QWEN_OOF',f,round(cm.metrics(d[va],cm.soc(d[va],h),h)[0]['soh'],4),flush=True)
    models=[fit_readout(z[k],d.y_soh.to_numpy(),cm.weight(d),s) for k,s in enumerate(SEEDS)]
    dest=GOAL/'qwen_readouts.joblib'; temp=dest.with_suffix('.partial')
    joblib.dump(models,temp,compress=3); temp.replace(dest)
    out=d[['cell','record','draw_ah','y_soc','y_soh']].copy()
    rows=[]
    for name,h in [(f'qwen_{s}',pred[k]) for k,s in enumerate(SEEDS)]+[('qwen',pred.mean(axis=0))]:
        out['h_'+name]=h
        rows.append(dict(model=name,**cm.metrics(d,cm.soc(d,h),h)[0]))
    while not (GOAL/'development_predictions.csv.gz').exists(): time.sleep(6)
    phys=pd.read_csv(GOAL/'development_predictions.csv.gz')
    assert np.array_equal(out.record,phys.record)
    for m in ['mix','boost','kernel','extra']:
        name='qwen_'+m; h=(out.h_qwen.to_numpy()+phys['h_'+m].to_numpy())/2
        out['h_'+name]=h
        rows.append(dict(model=name,**cm.metrics(d,cm.soc(d,h),h)[0]))
    cm.csv(GOAL/'qwen_predictions.csv.gz',out)
    cm.csv(GOAL/'qwen_scores.csv',pd.DataFrame(rows))
    print('QWEN_COMPLETE',[(r['model'],round(r['soc'],4),round(r['soh'],4)) for r in rows],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['embed','dev'])
    parser.add_argument('--models',required=True)
    parser.add_argument('--split',default='dev',choices=['dev','test'])
    args=parser.parse_args(); cm=module(args.models)
    if args.stage=='embed': embed(args,cm)
    else: dev(cm)
