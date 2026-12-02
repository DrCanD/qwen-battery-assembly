"""Causal replay at the original update timestamps after the 300-second observation."""
from qualify import *
from types import SimpleNamespace
def streams(et=False):
    sys.path.insert(0,str(W/'original'))
    import xjtu_causal_features as ft, xjtu_locked_test as replay
    dsets,cm=tables('test'); rows=[]; allcell=[]; sensitivity=[]
    prefix='et_' if et else ''
    models=['ET_fixed','ET_calibrated','NASM'] if et else ['llama_fixed','llama_calibrated','NASM','telemetry_baseline']
    for ds,(d,x) in dsets.items():
        result=pd.read_csv(O/(ds+'_predictions.csv.gz'))
        assert np.array_equal(result.record,d.record) and np.max(abs(result.y_soc-d.y_soc))<1e-10
        if et:
            other=pd.read_csv(O/(ds+'_et_predictions.csv.gz'));assert np.array_equal(result.record,other.record)
            for m in ['ET_fixed','ET_calibrated']:result[m+'_soh']=other[m+'_soh']
        caps={m:result[m+'_soh'].to_numpy() for m in models}
        assert all(np.min(c)>.1 and np.max(c)<1.4 for c in caps.values())
        if ds=='KIT':
            with np.load(O.parent/'KIT_WLTP_iki_hedef_v1/stream_test.npz',allow_pickle=False) as f:
                assert np.array_equal(f['record'],d.record)
                idx=np.repeat(np.arange(len(d)),f['counts']);y=f['y'];charge=f['draw']
                for m,h in caps.items():
                    sp=np.clip(1-charge/(3*h[idx]),0,1);diff=100*(sp-y)
                    obs=pd.DataFrame(dict(cell=d.cell.to_numpy()[idx],i=idx,ae=abs(diff),se=diff**2,low=np.where(y<.25,abs(diff),np.nan)))
                    agg=obs.groupby(['cell','i']).mean().groupby('cell').mean();agg['rmse']=np.sqrt(agg.se)
                    for c,a in agg.iterrows():allcell.append(dict(dataset=ds,model=m,cell=c,soc=a.ae,rmse=a.rmse,low_soc=a.low))
                    rows.append(dict(dataset=ds,model=m,points=len(y),cells=len(agg),soc=agg.ae.mean(),rmse=agg.rmse.mean(),low_soc=agg.low.mean(),worst_cell=agg.ae.max()))
        else:
            target=O/(prefix+'stream_xjtu');target.mkdir(exist_ok=True)
            def write(path,df):df.to_csv(path,index=False)
            replay.stream(SimpleNamespace(GOAL=target,csv=write),ft,d,caps,models)
            scores=pd.read_csv(target/'stream_scores.csv')
            details=pd.read_csv(target/'stream_cells.csv');allcell.extend(details.assign(dataset=ds).to_dict('records'))
            for _,a in scores.iterrows():rows.append(dict(dataset=ds,model=a.model,points=int(a.points),cells=int(a.cells),soc=a.soc,rmse=a.rmse,low_soc=a.low_soc,worst_cell=details[details.model==a.model].soc.max()))
            sens=pd.read_csv(target/'stream_sensitivity.csv');sens.to_csv(O/(('et_' if et else 'llama_')+'xjtu_sensor_sensitivity.csv'),index=False)
    df=pd.DataFrame(rows);old=pd.read_csv(OLD/'standalone_stream_scores.csv').set_index('dataset')
    for _,a in df[df.model=='NASM'].iterrows():
        assert a.points==old.loc[a.dataset,'points'] and abs(a.soc-old.loc[a.dataset,'soc'])<2.e-7
    df.to_csv(O/(prefix+'stream_scores.csv'),index=False);pd.DataFrame(allcell).to_csv(O/(prefix+'stream_cells.csv'),index=False)
    save(O/(prefix+'stream_complete.json'),dict(points=int(df[df.model=='NASM'].points.sum()),sha=sha(O/(prefix+'stream_scores.csv'))))
if __name__=='__main__':
    while not (O/'scoring_complete.json').exists():time.sleep(12)
    streams()
