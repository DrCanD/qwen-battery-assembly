from pathlib import Path
import argparse
import csv
import io
import json
import zipfile
import hashlib
import numpy as np
import pandas as pd

WORK=Path(__file__).resolve().parent
OUT=WORK.parent/'outputs'
OLD=WORK.parents[1]/'colab_sources/assembly'
BASELINE=WORK.parent/'baseline_recorded.zip'
NAMES={'reference':'llama.cpp Q8','reg':'Regresyon','fixed':'ET / NASM','calibrated':'ET / kalibre'}


def combine(output=None, baseline=BASELINE, regression=None, executorch=None):
    output = OUT if output is None else Path(output)
    runs = {"02_regresyon": regression or output/"02_regresyon",
            "03_executorch": executorch or output/"03_executorch"}
    cells=[]; resources=[]
    with zipfile.ZipFile(baseline) as z:
        assert z.testzip() is None
        if Path(baseline).resolve() == BASELINE.resolve():
            assert hashlib.sha256(z.read('summary.json')).hexdigest()=='7baf89a04638954a1f5b2f4d2fb1e2fb6651f6b67b43043c201bf021476f644e'
        base=json.loads(z.read('summary.json'))
        reg=json.loads((runs['02_regresyon']/'summary.json').read_text())
        et=json.loads((runs['03_executorch']/'summary.json').read_text())
        assert base['tests_complete'] and reg['complete'] and et['complete']
        for ds in ['XJTU','KIT']:
            frozen=pd.read_csv(z.open(ds+'_full_predictions.csv')).set_index('record')
            r=pd.read_csv(runs['02_regresyon']/(ds+'_predictions.csv')).set_index('record')
            e=pd.read_csv(runs['03_executorch']/(ds+'_et_pi_predictions.csv')).set_index('record')
            for key,df,pred in [('reference',frozen,'pi_'),('reg',r,'pi_'),('fixed',e,'pi_ET_fixed_'),('calibrated',e,'pi_ET_calibrated_')]:
                assert set(df.index)==set(frozen.index) and not df.index.duplicated().any()
                df=df.loc[frozen.index]
                assert np.array_equal(df.cell,frozen.cell)
                for target in ('soc','soh'):
                    np.testing.assert_allclose(df['y_'+target],frozen['y_'+target],rtol=0,atol=2e-10)
                x=pd.DataFrame(dict(cell=df.cell,soc_mae_pp=100*(df[pred+'soc']-df.y_soc).abs(),soh_mae_pp=100*(df[pred+'soh']-df.y_soh).abs()))
                q=x.groupby('cell').agg(records=('soc_mae_pp','size'),soc_mae_pp=('soc_mae_pp','mean'),soh_mae_pp=('soh_mae_pp','mean')).reset_index()
                q['dataset']=ds;q['model']=key
                cells.extend(q.to_dict('records'))
        for key,meta,sub in [('reference',base,None),('reg',reg,'02_regresyon'),('et',et,'03_executorch')]:
            timed=pd.read_csv(z.open('latency_observations.csv') if sub is None else runs[sub]/'latency_observations.csv')
            for row in meta['latency']:
                ds,nt=row['dataset'],row['threads']
                which=row.get('head',key)
                power=next(p for p in meta['energy'] if (p['dataset'],p['threads'],p.get('head',key))==(ds,nt,which))
                f=f'{ds}_{nt}t'+(f'_{which}' if key=='et' else '')+'_power.csv'
                frame=pd.read_csv(z.open(f) if sub is None else runs[sub]/f)
                rail=[c for c in frame if c.endswith('_W')]
                assert len(rail)==12 and power['read_errors']==0 and power['available']
                assert len(frame)==power['samples']
                a,b,c,d=power['monotonic_bounds_s']
                t=frame.monotonic_s.to_numpy();p=frame[rail].sum(axis=1).to_numpy()
                def energy(lo,hi):
                    times=np.r_[lo,t[(t>lo)&(t<hi)],hi]
                    return np.trapezoid(np.interp(times,t,p),times)
                gross=energy(b,c);idle=(energy(a,b)+energy(c,d))/(b-a+d-c)
                net=gross-idle*(c-b)
                n=power['requests']
                np.testing.assert_allclose([gross/n,net/n],[power['gross_J_per_estimate'],power['above_idle_J_per_estimate']],rtol=1e-8,atol=1e-9)
                obs=timed[(timed.dataset==ds)&(timed.threads==nt)]
                if key=='et':obs=obs[obs['head']==which]
                assert len(obs)==32
                np.testing.assert_allclose(np.quantile(obs.ms,[.5,.95]),[row['p50_ms'],row['p95_ms']])
                resources.append(dict(dataset=ds,model=which,threads=nt,timing_n=len(obs),p50_ms=row['p50_ms'],p95_ms=row['p95_ms'],peak_RSS_MiB=row['peak_engine_RSS_MiB'],
                    requests=n,load_s=c-b,pmic_samples=len(frame),pmic_load_samples=(frame.phase=='load').sum(),idle_W=idle,gross_block_J=gross,above_idle_block_J=net,
                    gross_J_per_estimate=gross/n,above_idle_J_per_estimate=net/n))
    frame=pd.DataFrame(cells)
    frame['both_below_one']=(frame.soc_mae_pp<1)&(frame.soh_mae_pp<1)
    frame.to_csv(output/'Pi5_dogruluk_hucreleri.csv',index=False)
    frame.groupby(['dataset','model'],as_index=False).agg(records=('records','sum'),cells=('cell','size'),soc_mae_pp=('soc_mae_pp','mean'),soh_mae_pp=('soh_mae_pp','mean'),
        worst_soc_mae_pp=('soc_mae_pp','max'),worst_soh_mae_pp=('soh_mae_pp','max'),both_below_one=('both_below_one','sum')).to_csv(output/'Pi5_dogruluk_ozeti.csv',index=False)
    pd.DataFrame(resources).to_csv(output/'Pi5_donanim_ozeti.csv',index=False)

if __name__=='__main__':
    parser = argparse.ArgumentParser(description="Aggregate cell errors and warm-request resource measurements.")
    parser.add_argument("--baseline", type=Path, help="ZIP exported from a completed llama.cpp board run")
    parser.add_argument("--regression", type=Path, help="Completed regression run directory")
    parser.add_argument("--executorch", type=Path, help="Completed ExecuTorch run directory")
    parser.add_argument("--output", type=Path, help="New directory for result tables")
    args = parser.parse_args()
    if all(value is None for value in vars(args).values()):
        combine()
    elif all(value is not None for value in vars(args).values()):
        args.output.mkdir(parents=True, exist_ok=False)
        combine(**vars(args))
    else:
        parser.error("Pass all four options to score a new set of runs.")
