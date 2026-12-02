"""Recompute the cell-level statistics and contrasts independently from the saved outputs."""
from bootstrap import W,O,OLD,save,sha
from pathlib import Path
import json,os,sys,time
import numpy as np
import pandas as pd
def audit():
    names=['telemetry_baseline','NASM','llama_fixed','llama_calibrated','ET_fixed','ET_calibrated']
    rows=[];det=[];paired=[];deltas=[];draws=10000
    for ds in ['XJTU','KIT']:
        main=pd.read_csv(O/(ds+'_predictions.csv.gz'));et=pd.read_csv(O/(ds+'_et_predictions.csv.gz'))
        assert main.record.is_unique and np.array_equal(main.record,et.record) and np.array_equal(main.cell,et.cell)
        for label in ['y_soc','y_soh']:assert np.max(abs(main[label]-et[label]))<1.e-10
        for col in et:
            if col.startswith('ET_'):main[col]=et[col]
        expected=pd.concat([pd.read_csv(O/'scores.csv'),pd.read_csv(O/'et_scores.csv')])
        ref=expected[expected.dataset==ds].set_index('model')
        rng=np.random.default_rng(20261130);cells=sorted(main.cell.unique());inds=rng.integers(len(cells),size=(draws,len(cells)))
        frames={}
        for nm in names:
            err=pd.DataFrame({t:100*(main[nm+'_'+t]-main['y_'+t]) for t in ['soc','soh']});assert np.isfinite(err.to_numpy()).all()
            per=err.abs().groupby(main.cell).mean().loc[cells];frames[nm]=per
            rate=(per<1).all(axis=1);s=per.mean();worst=per.max()
            assert np.max(np.abs(s.to_numpy()-ref.loc[nm,['soc','soh']].to_numpy(dtype=float)))<1.e-8 and int(rate.sum())==int(ref.loc[nm,'both_cells'])
            rows.append(dict(dataset=ds,model=nm,soc=s.soc,soh=s.soh,both_cells=int(rate.sum()),cells=len(cells),records=len(main),worst_soc=worst.soc,worst_soh=worst.soh))
            for cell,sc in per.iterrows():det.append(dict(dataset=ds,model=nm,cell=cell,soc=sc.soc,soh=sc.soh))
        for nm in names:
            if nm=='NASM':continue
            for target in ['soc','soh']:
                vals=(frames[nm][target]-frames['NASM'][target]).to_numpy();lo,hi=np.quantile(vals[inds].mean(axis=1),[.025,.975])
                paired.append(dict(dataset=ds,model=nm,target=target,mean_difference_pp=vals.mean(),ci_low=lo,ci_high=hi))
                raw=100*np.abs(main[nm+'_'+target]-main['NASM_'+target])
                deltas.append(dict(dataset=ds,model=nm,target=target,p50=raw.median(),p95=raw.quantile(.95),maximum=raw.max()))
    pd.DataFrame(rows).to_csv(O/'all_scores.csv',index=False);pd.DataFrame(det).to_csv(O/'all_cells.csv',index=False)
    pd.DataFrame(paired).to_csv(O/'all_paired_intervals.csv',index=False);pd.DataFrame(deltas).to_csv(O/'all_disagreements.csv',index=False)
    arm=pd.read_csv(O/'arm_holdout_records.csv');records=[]
    for cohort,panel in [('development',pd.read_csv(O/'arm_functional.csv')),('test',arm)]:
        for ds,part in panel.groupby('dataset'):
            for t in ['soc','soh']:
                dif=100*abs(part['arm_'+t]-part['x86_'+t]);records.append(dict(cohort=cohort,dataset=ds,target=t,n=len(part),mean=dif.mean(),maximum=dif.max()))
    assert len(arm)==18 and arm.cell.nunique()==18
    pd.DataFrame(records).to_csv(O/'architecture_agreement.csv',index=False)
    latency=pd.read_csv(O/'latency.csv');e=pd.read_csv(O/'et_latency.csv')
    e=e.assign(mode='ExecuTorch_XNNPACK',threads=1,phase='ET_resident')
    pd.concat([latency[['dataset','mode','threads','phase','n','p50_ms','p95_ms','peak_MiB']],e[['dataset','mode','threads','phase','n','p50_ms','p95_ms','peak_MiB']]]).to_csv(O/'all_latency.csv',index=False)
    verified=['all_scores.csv','all_cells.csv','all_paired_intervals.csv','all_disagreements.csv','all_latency.csv','architecture_agreement.csv','stream_scores.csv','et_stream_scores.csv','gguf_audit.json','method_lock.json','calibration_lock.json','et_lock.json','et_calibration_lock.json','arm_complete.json','arm_panel_complete.json','et_timing_complete.json','stream_complete.json','et_stream_complete.json','scoring_complete.json','et_complete.json']
    save(O/'edge_study_complete.json',dict(complete=True,physical_cells=18,records=1641,stream_points=103334,arm_development=8,arm_holdout=18,sha256={f:sha(O/f) for f in verified}))
if __name__=='__main__':
    while not all((O/f).exists() for f in ['et_stream_complete.json','et_timing_complete.json','scoring_complete.json','et_complete.json','arm_panel_complete.json','stream_complete.json']):time.sleep(15)
    audit()
