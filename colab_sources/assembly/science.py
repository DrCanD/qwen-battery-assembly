"""Independent numerical audit, strong calibration baseline, paired budget intervals."""
from pathlib import Path
import json,sys,time
OUT=Path('/content/drive/MyDrive/Research/Qwen_Batarya_SoC_SoH/runs/ASM_Qwen_SoC_SoH_v1')
if __name__=='__main__':
    spec=OUT/'comparison_protocol.json'
    if not spec.is_file():
        spec.write_text(json.dumps({'absolute_accuracy':'cell-macro MAE below 1 pp on both outputs',
            'less_measurement_contrast':'NASM at k references versus wide partial-charge Ridge or common telemetry at 2k; same target cells and nested draws',
            'equal_accuracy_margin_pp':.1,'uncertainty':'one-sided joint 95% resampling upper limits across adjacent budgets and both endpoints within each direction and comparator, resample target test cells and calibration draws independently',
            'interpretation':'exploratory; target panels previously seen; early results available before this supplementary analysis'},indent=2))
    while not (OUT/'archive_complete.json').is_file() or not (OUT/'systems_complete.json').is_file():time.sleep(10)
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
sys.path.insert(0,'/content/battery_asm_v1/experiment')
from experiment import cm,qm,kit,savej,NOM
from transfer import panels,scores,summarize,DRAWS,BUDGETS,TAG
def early_wide(data):
    items=[]
    for src in NOM:
        dst=next(n for n in NOM if n!=src);v=data[dst];dev=v['dev'];test=v['test']
        fields=kit.getcols(dev,'wide_partial') if dst=='KIT' else [f for f in [*qm.groups()['charge'],*qm.groups()['taper']] if f.endswith('_q')]
        for s in DRAWS:
            for k in BUDGETS:
                if k==0:h=np.ones(len(test))
                else:
                    subset=np.array([r for c in v['draws'][s][:k] for r in v['cal'][c]]);d=dev.iloc[subset]
                    prep=kit.scale_fit(d,fields)
                    if prep is None:h=np.full(len(test),d.y_soh.mean())
                    else:h=Ridge(alpha=.01).fit(kit.transform(d,prep),d.y_soh).predict(kit.transform(test,prep))
                for cell,(soc,soh) in scores(test,h,dst).items():items.append((src+'→'+dst,'full','Wide_charge','target_protocol_ridge',k,2*k,s,cell,soc,soh))
    return pd.DataFrame(items,columns=['direction','panel','model','adapter','cells_cal','references','draw','cell','soc','soh'])
def check_predictions():
    rows=[]
    for n,nn in NOM.items():
        a=pd.read_csv(OUT/(n+'_native_predictions.csv.gz'));b=pd.read_csv(OUT/(n+'_matched_readout_predictions.csv.gz'))
        assert np.array_equal(a.record,b.record)
        names=[(a,'NASM_Q8_Qwen'),(a,'NASM_Q8_hybrid'),(a,'PyTorch_FP16_Qwen'),(a,'PyTorch_FP16_hybrid'),(a,'NASM_Q8_physical'),
               (b,'NASM_Q8_retrained_Qwen'),(b,'NASM_Q8_retrained_hybrid'),(b,'PyTorch_FP16_retrained_Qwen'),(b,'PyTorch_FP16_retrained_hybrid')]
        for d,m in names:
            h=d[m+'_soh']
            # Pandas reads the original float32 XJTU kernel predictions as float64 from CSV.
            # Restore their original dtype before independently reconstructing both estimates.
            if n=='XJTU' and m=='NASM_Q8_physical':h=h.astype(np.float32)
            sp=np.clip(1-a.draw_ah/(nn*np.clip(h,.1,1.4)),0,1)
            assert np.max(abs(sp-d[m+'_soc']))<1.e-8
            for c,ix in a.groupby('cell').indices.items():
                rows.append(dict(dataset=n,model=m,cell=c,soc=100*abs(sp.iloc[ix]-a.y_soc.iloc[ix]).mean(),soh=100*abs(h.iloc[ix]-a.y_soh.iloc[ix]).mean()))
    d=pd.DataFrame(rows)
    v=pd.read_csv(OUT/'assembly_summary.csv').set_index(['dataset','engine','model'])
    w=pd.read_csv(OUT/'matched_readout_scores.csv').set_index(['dataset','mode'])
    for (name,m),g in d.groupby(['dataset','model']):
        if 'retrained' in m:expected=w.loc[(name,m)]
        else:
            eng='NASM_Q8' if m.startswith('NASM') else 'PyTorch_FP16';expected=v.loc[(name,eng,m[len(eng)+1:])]
        for target in ['soc','soh']: assert abs(g[target].mean()-expected[target])<1.e-8
    out=[]
    pairs=[('NASM_Q8_Qwen','PyTorch_FP16_Qwen'),('NASM_Q8_hybrid','PyTorch_FP16_hybrid'),
           ('NASM_Q8_retrained_Qwen','PyTorch_FP16_retrained_Qwen'),('NASM_Q8_retrained_hybrid','PyTorch_FP16_retrained_hybrid'),
           ('NASM_Q8_retrained_Qwen','NASM_Q8_physical'),('NASM_Q8_retrained_hybrid','NASM_Q8_physical')]
    for name,g in d.groupby('dataset'):
        for a,b in pairs:
            row=dict(dataset=name,model=a,comparator=b)
            for t in ['soc','soh']:
                p=g.pivot(index='cell',columns='model',values=t);z=(p[a]-p[b]).to_numpy()
                rng=np.random.default_rng(TAG);s=rng.choice(z,(10000,len(z))).mean(1)
                row.update({t:z.mean(),t+'_lo':np.quantile(s,.025),t+'_hi':np.quantile(s,.975)})
            out.append(row)
    pd.DataFrame(out).to_csv(OUT/'paired_in_domain.csv',index=False)
    return d
def contrasts(early,arch):
    result=[]
    for scenario,df,adapter in [('early',early,'residual_RBF'),('archive',arch,'source_plus_target_ridge')]:
        df=df[df.panel=='full']
        for direction,g in df.groupby('direction'):
            def lookup(m,ad,b,t):
                return g[(g.model==m)&(g.adapter==ad)&(g.references==b)].pivot(index='draw',columns='cell',values=t)
            for comparator,ad in [('Wide_charge','target_protocol_ridge'),('Telemetry',adapter)]:
                budgets=sorted(set(g.references));keys=[];tables=[];absolute=[]
                for k in budgets:
                    if k==0 or 2*k not in budgets:continue
                    for target in ['soc','soh']:
                        aa=lookup('NASM_Q8',adapter,k,target);bb=lookup(comparator,ad,2*k,target)
                        assert aa.shape==bb.shape and aa.notna().all().all()
                        keys.append((k,target));tables.append((aa-bb).to_numpy());absolute.append(aa.to_numpy().mean())
                t=np.stack(tables);mu=t.mean(axis=(1,2));nc=t.shape[2];ns=t.shape[1];rng=np.random.default_rng(TAG)
                boot=[]
                for j in range(20):
                    ix=rng.integers(ns,size=(100,ns));jx=rng.integers(nc,size=(100,nc))
                    boot.append(t[:,ix[:,:,None],jx[:,None,:]].mean(axis=(2,3)))
                boot=np.concatenate(boot,axis=1)
                envelope=np.quantile((boot-mu[:,None]).max(axis=0),.95)
                for j,(k,target) in enumerate(keys):
                    result.append(dict(scenario=scenario,direction=direction,comparator=comparator,adapter=adapter,asm_references=k,
                       baseline_references=2*k,target=target,asm_mae=absolute[j],delta=mu[j],upper95_joint=mu[j]+envelope,margin=.1))
    pd.DataFrame(result).to_csv(OUT/'paired_half_budget.csv',index=False)
def main():
    data=panels();wide=early_wide(data);wide.to_csv(OUT/'early_wide_cells.csv.gz',index=False)
    old=pd.read_csv(OUT/'transfer_cells.csv.gz');native=pd.read_csv(OUT/'native_transfer_cells.csv.gz')
    early=pd.concat([old,native,wide],ignore_index=True)
    arch=pd.read_csv(OUT/'archive_cells.csv.gz');a,_=summarize(early)
    a.to_csv(OUT/'early_all_models.csv',index=False)
    check_predictions()
    contrasts(early,arch)
    files=['assembly_summary.csv','matched_readout_scores.csv','native_stream_scores.csv','early_all_models.csv','archive_summary.csv',
       'paired_cpu_summary.csv','paired_cpp_nasm_test.csv','paired_half_budget.csv','paired_in_domain.csv','transfer_differences.csv',
       'native_transfer_differences.csv','archive_differences.csv','energy_counter_audit.json']
    savej(OUT/'study_complete.json',dict(sha256={f:cm.digest(OUT/f) for f in files},test_rows={k:len(v['test']) for k,v in data.items()},
          physical_cells={k:int(v['test'].cell.nunique()) for k,v in data.items()},independent_recalculation='all nine named outputs x both targets within 1e-8 pp'))
if __name__=='__main__':
    with threadpool_limits(1):main()
