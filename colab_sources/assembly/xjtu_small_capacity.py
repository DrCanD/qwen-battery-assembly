"""Cell-balanced 2-layer control model for the same causal XJTU capacity inputs."""
import argparse
import importlib.util
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F


SEEDS=[261129,261130,261131]
STEPS=850
BATCH=192


class CapacityMLP(nn.Sequential):
    def __init__(self,width):
        super().__init__(nn.Linear(width,112),nn.SiLU(),nn.Linear(112,64),nn.SiLU(),nn.Linear(64,1))


def train(cm,d):
    device='cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(1)
    prep=cm.fit_input(d,cm.early_features(d))
    x=torch.as_tensor(cm.model_x(d,prep),device=device)
    y=torch.as_tensor(d.y_soh.to_numpy(),dtype=torch.float32,device=device)
    q=torch.as_tensor(d.draw_ah.to_numpy()/2,dtype=torch.float32,device=device)
    true_soc=torch.as_tensor(d.y_soc.to_numpy(),dtype=torch.float32,device=device)
    w=cm.weight(d); mean=float(np.average(d.y_soh,weights=w))
    age_scale=.05
    sample_w=torch.as_tensor(w/w.sum(),dtype=torch.float32,device=device)
    states=[]; coverage=[]
    for seed in SEEDS:
        torch.manual_seed(seed)
        net=CapacityMLP(x.shape[1]).to(device)
        optim=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.004)
        rng=torch.Generator(device=device);rng.manual_seed(seed)
        ii=torch.multinomial(sample_w,STEPS*BATCH,replacement=True,generator=rng).reshape(STEPS,BATCH)
        count=int(ii.unique().numel());coverage.append(count)
        for j,idx in enumerate(ii):
            target=y[idx]
            h=mean+age_scale*net(x[idx]).squeeze(1)
            ps=1-q[idx]/h.clamp_min(.3)
            loss=F.smooth_l1_loss((h-target)/age_scale,torch.zeros_like(target),beta=.13)
            loss+=.4*F.smooth_l1_loss((ps-true_soc[idx])/age_scale,torch.zeros_like(target),beta=.13)
            for pg in optim.param_groups:
                pg['lr']=.0015*(.12+.88*(1.+np.cos(np.pi*j/(STEPS-1)))/2)
            optim.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),3.);optim.step()
        states.append({n:p.detach().cpu().numpy().copy() for n,p in net.state_dict().items()})
    return {'prep':prep,'states':states,'mean':mean,'scale':age_scale,'seeds':SEEDS,
            'steps':STEPS,'coverage':coverage,'training_records':len(d)}


@torch.inference_mode()
def predict(cm,model,d):
    x=torch.tensor(cm.model_x(d,model['prep']),dtype=torch.float32)
    pred=[]
    for state in model['states']:
        net=CapacityMLP(x.shape[1]);net.load_state_dict({n:torch.tensor(v) for n,v in state.items()})
        pred.append(model['mean']+model['scale']*net.eval()(x).squeeze(1).numpy())
    return np.stack(pred)


def run(cm):
    g=cm.GOAL
    while not (g/'features_dev/audit.json').exists(): time.sleep(7)
    d=cm.table('dev'); fold=d.cell.map(cm.dev_folds(d)).to_numpy(); out=np.zeros((3,len(d)))
    coverage={}
    for f in range(5):
        va=fold==f;m=train(cm,d[~va]);out[:,va]=predict(cm,m,d[va])
        coverage[str(f)]={'n':m['training_records'],'seen':m['coverage']}
        h=out[:,va].mean(axis=0)
        print('SMALL_GROUP',f,round(cm.metrics(d[va],cm.soc(d[va],h),h)[0]['soh'],4),flush=True)
    full=train(cm,d)
    tmp=g/'small_capacity.joblib.partial';joblib.dump(full,tmp,compress=3);tmp.replace(g/'small_capacity.joblib')
    rows=[]; preds=d[['cell','record']].copy()
    for label,h in [('mlp',out.mean(axis=0))]+[(f'mlp_{s}',out[k]) for k,s in enumerate(SEEDS)]:
        preds['h_'+label]=h
        rows.append(dict(model=label,**cm.metrics(d,cm.soc(d,h),h)[0]))
    while not (g/'qwen_predictions.csv.gz').exists():time.sleep(7)
    q=pd.read_csv(g/'qwen_predictions.csv.gz')
    assert np.array_equal(q.record,d.record)
    h=(q.h_qwen.to_numpy()+out.mean(axis=0))/2
    preds['h_qwen_mlp']=h
    rows.append(dict(model='qwen_mlp',**cm.metrics(d,cm.soc(d,h),h)[0]))
    cm.csv(g/'small_predictions.csv.gz',preds)
    cm.savej(g/'small_coverage.json',coverage)
    cm.csv(g/'small_scores.csv',pd.DataFrame(rows))
    print('SMALL_COMPLETE',[(r['model'],round(r['soc'],4),round(r['soh'],4)) for r in rows],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--models',required=True)
    args=parser.parse_args();spec=importlib.util.spec_from_file_location('capacity_models',Path(args.models))
    cm=importlib.util.module_from_spec(spec);spec.loader.exec_module(cm);run(cm)
