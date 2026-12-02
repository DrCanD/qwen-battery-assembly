"""Freeze development-selected models, then evaluate the six historical cells once."""
import argparse
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


def mod(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def freeze(args,cm,ft):
    goal=cm.GOAL
    lockpath=goal/'model_lock.json'
    files={'features':args.features,'models':args.models,'qwen':args.qwen,'small':args.small,'evaluator':__file__,
           'replay':'/content/xjtu_replay_stage.py','pilot':'/content/xjtu_pilot_stage.py',
           'physical_weights':goal/'capacity_models.joblib','qwen_weights':goal/'qwen_readouts.joblib',
           'cv_physical':goal/'development_scores.csv','cv_qwen':goal/'qwen_scores.csv',
           'physical_oof':goal/'development_predictions.csv.gz','qwen_oof':goal/'qwen_predictions.csv.gz',
           'dev_telemetry':goal/'features_dev/audit.json','dev_folds':goal/'folds.json',
           'cv_design':goal/'diagnostic_design.json','protocol_transfer':goal/'leave_B5_out.csv',
           'small_weights':goal/'small_capacity.joblib','cv_small':goal/'small_scores.csv',
           'small_oof':goal/'small_predictions.csv.gz'}
    sha={k:cm.digest(v) for k,v in files.items()}
    if lockpath.exists():
        locked=cm.readj(lockpath)
        assert locked['sha']==sha, 'Locked weight, data or code changed'
        return locked
    scores=pd.concat([pd.read_csv(goal/f) for f in ['development_scores.csv','qwen_scores.csv','small_scores.csv']])
    scores['objective']=scores[['soc','soh']].max(axis=1)
    names=['extra','boost','kernel','mix','qwen','qwen_extra','qwen_boost','qwen_kernel','qwen_mix','mlp','qwen_mlp']
    candidates=scores[scores.model.isin(names)].sort_values(['objective','model'])
    assert set(candidates.model)==set(names) and (candidates.cells==49).all()
    primary=candidates.iloc[0]; q=candidates[candidates.model.str.startswith('qwen')].iloc[0]
    pure=candidates[candidates.model=='qwen'].iloc[0]
    if primary.objective>=1 or q.objective>=1:
        raise RuntimeError(f'Development gate not reached: primary {primary.objective}, Qwen {q.objective}')
    lock={'utc':pd.Timestamp.now(tz='UTC').isoformat(),'primary':str(primary.model),'qwen_comparison':str(q.model),
          'qwen_only':'qwen','criterion':'unrounded mean over physical-cell MAE in percentage points <1.0 for each target',
          'dev_primary':[float(primary.soc),float(primary.soh)],'dev_qwen':[float(q.soc),float(q.soh)],
          'dev_qwen_only':[float(pure.soc),float(pure.soh)],'n_development_cells':49,
          'manifests':ft.MANIFEST,'sha':sha,'all_main_models':names,
          'scope':'verified full start, 300-second prefix, observed partial charge, no previous measured capacity',
          'assisted_baseline':'last completed comparable reference; mixed physical fallback if missing',
          'holdout_comparisons':'all listed weights fixed without heldout scores or records'}
    cm.savej(lockpath,lock)
    print('MODEL_FROZEN',json.dumps({k:lock[k] for k in ['utc','primary','dev_primary','qwen_comparison','dev_qwen']}),flush=True)
    return lock


def replay_test(cm,ft):
    stage=mod('replay','/content/xjtu_replay_stage.py')
    out=cm.GOAL/'replay_test'; cellroot=out/'cells'; cellroot.mkdir(parents=True,exist_ok=True)
    metas={}; test={}
    lockhash=cm.digest(cm.GOAL/'model_lock.json')
    for task in ['soc','soh']:
        directory=ft.SOURCE/'final_evaluation_v1/bundles'/('XJTU_'+task)
        assert cm.digest(directory/'manifest.json')==ft.MANIFEST[task]
        m=cm.readj(directory/'manifest.json'); metas[task]=m
        assert cm.digest(directory/'test.npz')==m['files_sha256']['test.npz']
        with np.load(directory/'test.npz',allow_pickle=False) as f:
            test[task]={k:f[k] for k in ('X','y','record_id','cell_id')}
        assert set(test[task]['cell_id'])==set(m['counts']['heldout_cells'])
    m=metas['soc']
    cells=set(m['counts']['heldout_cells'])
    assert len(cells)==6 and cells.isdisjoint(m['counts']['development_cells'])
    code=m['source_metadata']['source_code_sha256']
    assert code==metas['soh']['source_metadata']['source_code_sha256']
    expected={v['cell_id']:v['source_sha256'] for v in m['source_metadata']['source_qualification']}
    report={'status':'RUNNING','model_lock_sha256':lockhash,'cells':[]}
    cm.savej(out/'replay_report.json',report)
    try:
        with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(ft.SOURCE/'new_sources_batch1_v3.zip') as ar:
            root=Path(tmp)
            names=['prepare_remote.py','bundles.py','features.py','qualify_records.py','adapters/xjtu.py',
                   'adapters/evtol.py','adapters/nasa_rw.py','remote_source_plan.json']
            for n in names: ar.extract(n,root)
            assert cm.digest(root/'remote_source_plan.json')==m['source_metadata']['source_split_plan_sha256']
            for n,h in code.items(): assert cm.digest(root/('adapters/xjtu.py' if n=='adapter.py' else n))==h
            sys.path.insert(0,str(root))
            import bundles, features, prepare_remote, qualify_records
            modules=(bundles,features,prepare_remote,qualify_records)
            assert all(Path(v.__file__).resolve().is_relative_to(root.resolve()) for v in (*modules,prepare_remote.xjtu))
            plan=cm.readj(root/'remote_source_plan.json')['families']['XJTU']
            selected=[s for s in plan['files'] if s['cell_id'] in cells]
            assert {s['cell_id'] for s in selected}==cells
            for src in selected:
                c=src['cell_id']; dest=cellroot/(c+'.npz'); rec=cellroot/(c+'.json')
                if dest.exists() and rec.exists():
                    prior=cm.readj(rec)
                    if prior['lock']==lockhash and prior['npz_sha256']==cm.digest(dest):
                        report['cells'].append(prior['counts']); continue
                print('TEST_REPLAY_START',c,flush=True)
                with tempfile.TemporaryDirectory() as cache:
                    arrays,counts=stage.replay_cell(src,expected[c],code,metas,test,Path(cache)/'cache',modules)
                stage.save_npz(dest,arrays)
                cm.savej(rec,{'lock':lockhash,'counts':counts,'npz_sha256':cm.digest(dest)})
                report['cells'].append(counts); cm.savej(out/'replay_report.json',report)
                print('TEST_REPLAY_PASS',c,counts['paired_unique_records'],flush=True)
        report['status']='PASS'; cm.savej(out/'replay_report.json',report)
    except Exception as exc:
        report.update(status='FAILED',error=str(exc)); cm.savej(out/'replay_report.json',report)
        raise


def forecast(cm,qm,small,d):
    models=joblib.load(cm.GOAL/'capacity_models.joblib')
    readout=joblib.load(cm.GOAL/'qwen_readouts.joblib')
    z=qm.assembled('test',d)
    outputs=cm.predict_models(models,d)
    each=[qm.predict_readout(m,z[k]) for k,m in enumerate(readout)]
    outputs['qwen']=np.mean(each,axis=0)
    for k in cm.PHYSICAL:
        outputs['qwen_'+k]=.5*outputs[k]+.5*outputs['qwen']
    outputs['mlp']=small.predict(cm,joblib.load(cm.GOAL/'small_capacity.joblib'),d).mean(axis=0)
    outputs['qwen_mlp']=.5*outputs['qwen']+.5*outputs['mlp']
    for seed,arr in zip(qm.SEEDS,each): outputs['qwen_seed'+str(seed)]=arr
    outputs['nominal']=np.ones(len(d))
    outputs['last_reference']=d.previous_ref_soh.fillna(pd.Series(outputs['mix'],index=d.index)).to_numpy()
    return outputs


def stream(cm,ft,d,forecasts,names):
    # Evaluate a functioning, causal 60-second output with ordinary [0,1] clipping.
    rows=[]; sens=[]
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(ft.SOURCE/'new_sources_batch1_v3.zip') as ar:
        mp=Path(ar.extract('adapters/xjtu.py',tmp))
        adapter=mod('stream_adapter',mp)
        plan=json.loads(ar.read('remote_source_plan.json'))['families']['XJTU']
        for src in plan['files']:
            c=src['cell_id']
            valid=np.flatnonzero(d.cell==c)
            if not len(valid): continue
            ids={d.record[i]:i for i in valid}
            seen=set()
            for rec in adapter.iter_records(src['path'],batch=src['batch'],cell_id=c):
                rid=rec['record_id']
                if rid not in ids: continue
                seen.add(rid); j=ids[rid]; t=rec['t_s']; q=ft.cumulative(t,rec['current_a'])
                grid=np.arange(300.,t[-1]+1.e-8,60.)
                draw=q[np.searchsorted(t,grid,side='right')-1]
                actual=1-draw/q[-1]
                assert abs(q[-1]/2-d.y_soh[j])<2e-7
                for name in names:
                    cap=2*forecasts[name][j]
                    pred=np.clip(1-draw/cap,0,1)
                    err=100*(pred-actual)
                    rows.append(dict(model=name,cell=c,record=rid,n=len(err),mae=np.abs(err).mean(),
                                     mse=np.mean(err**2),low_points=int((actual<.25).sum()),
                                     low_mae=np.abs(err[actual<.25]).mean() if np.any(actual<.25) else np.nan))
                    if name==names[0]:
                        for cond,gain,offset,initial in [('nominal',1,0,1),('current_gain_plus_0.5pct',1.005,0,1),
                                                         ('current_bias_plus_10mA',1,.010,1),('start_minus_2pp',1,0,.98)]:
                            time_at_sample=t[np.searchsorted(t,grid,side='right')-1]
                            changed=np.clip(initial-(gain*draw+offset*time_at_sample/3600.)/cap,0,1)
                            sens.append(dict(cell=c,record=rid,scenario=cond,mae=np.mean(abs(changed-actual))*100))
            assert seen==set(ids)
            print('STREAM_PASS',c,len(ids),flush=True)
    sr=pd.DataFrame(rows)
    cm.csv(cm.GOAL/'stream_record_scores.csv.gz',sr)
    cell=sr.groupby(['model','cell']).agg(soc=('mae','mean'),mse=('mse','mean'),points=('n','sum'),
                                         low_soc=('low_mae','mean')).reset_index()
    cell['rmse']=np.sqrt(cell.mse)
    cm.csv(cm.GOAL/'stream_cells.csv',cell)
    summary=cell.groupby('model').agg(soc=('soc','mean'),rmse=('rmse','mean'),low_soc=('low_soc','mean'),
                                       points=('points','sum'),cells=('cell','count')).reset_index()
    cm.csv(cm.GOAL/'stream_scores.csv',summary)
    s=pd.DataFrame(sens).groupby(['scenario','cell']).mae.mean().groupby('scenario').mean()
    cm.csv(cm.GOAL/'stream_sensitivity.csv',s.reset_index())


def score(args,cm,ft,locked):
    qm=mod('qwen_capacity',args.qwen)
    small=mod('small_capacity',args.small)
    d=cm.table('test')
    assert d.cell.nunique()==6
    h=forecast(cm,qm,small,d)
    result=[]; per=[]; bands=[]
    predictions=d[['cell','batch','record','cycle','time','draw_ah','y_soc','y_soh','previous_ref_gap']].copy()
    names=list(dict.fromkeys([locked['primary'],locked['qwen_comparison'],'qwen','last_reference']))
    for name,cap in h.items():
        sp=cm.soc(d,cap)
        metrics,c=cm.metrics(d,sp,cap); result.append(dict(model=name,**metrics))
        c['model']=name;per.append(c)
        predictions['pred_soc_'+name]=sp; predictions['pred_soh_'+name]=cap
        if name in names:
            for band,mask in [('soc_lt25',d.y_soc<.25),('soh_90_100',d.y_soh>=.90),
                              ('soh_80_90',(d.y_soh>=.80)&(d.y_soh<.90)),('soh_lt80',d.y_soh<.80)]:
                if mask.any(): bands.append(dict(model=name,band=band,**cm.metrics(d[mask],sp[mask],cap[mask])[0]))
    cm.csv(cm.GOAL/'test_predictions.csv.gz',predictions)
    cm.csv(cm.GOAL/'test_scores.csv',pd.DataFrame(result))
    cm.csv(cm.GOAL/'test_cells.csv',pd.concat(per,ignore_index=True))
    cm.csv(cm.GOAL/'test_bands.csv',pd.DataFrame(bands))
    metrics=next(m for m in result if m['model']==locked['primary'])
    qp=next(m for m in result if m['model']=='qwen')
    print('LOCKED_TEST_SCORED',locked['primary'],metrics,'Qwen',qp,flush=True)
    stream(cm,ft,d,h,names)
    cm.savej(cm.GOAL/'final_receipt.json',{'lock':cm.digest(cm.GOAL/'model_lock.json'),'primary':metrics,
            'primary_model':locked['primary'],'qwen_only':qp,'pass':bool(max(metrics['soc'],metrics['soh'])<1),
            'files':{p.name:cm.digest(p) for p in [cm.GOAL/i for i in [
                'test_predictions.csv.gz','test_scores.csv','test_cells.csv','test_bands.csv',
                'stream_record_scores.csv.gz','stream_scores.csv','stream_sensitivity.csv']]}})


def main(args):
    cm=mod('capacity_models',args.models); ft=mod('causal_features',args.features)
    locked=freeze(args,cm,ft)
    if args.stage=='freeze':return
    if (cm.GOAL/'final_receipt.json').exists():
        assert cm.readj(cm.GOAL/'final_receipt.json')['lock']==cm.digest(cm.GOAL/'model_lock.json')
        print('Existing locked final result');return
    cmds={'feature_test':[args.features,'--split','test'],
          'qwen_test_encoding':[args.qwen,'embed','--models',args.models,'--split','test']}
    processes=[]
    try:
        for name,cmd in cmds.items():
            with (cm.GOAL/(name+'.log')).open('a') as log:
                proc=subprocess.Popen([sys.executable,'-u',*map(str,cmd)],stdout=log,stderr=subprocess.STDOUT)
            processes.append((name,proc))
        replay_test(cm,ft)
        while any(p.poll() is None for _,p in processes):
            for name,p in processes:
                if p.poll() not in (None,0): raise RuntimeError(name+' failed, see stage log')
            time.sleep(5)
        for name,p in processes:
            if p.returncode!=0: raise RuntimeError(name+' failed')
        score(args,cm,ft,locked)
        print('FINAL_COMPLETE',flush=True)
    finally:
        for _,p in processes:
            if p.poll() is None: p.terminate()


if __name__=='__main__':
    pa=argparse.ArgumentParser(description=__doc__)
    pa.add_argument('stage',choices=['freeze','evaluate'])
    for name in ['features','models','qwen','small']: pa.add_argument('--'+name,required=True)
    main(pa.parse_args())
