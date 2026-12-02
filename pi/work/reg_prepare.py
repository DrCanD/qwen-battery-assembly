from pathlib import Path
import hashlib
import json
import warnings
import zipfile
import joblib
import pandas as pd
import numpy as np
from sklearn.exceptions import InconsistentVersionWarning

WORK=Path(__file__).resolve().parent
OLD=WORK.parents[1]/'colab_sources/assembly'
REF=WORK.parent/'baseline_recorded.zip'
warnings.filterwarnings('ignore',category=InconsistentVersionWarning)


def params(ds):
    root=WORK/'inputs/reg'/ds
    lock=json.loads((root/'model_lock.json').read_text())
    path=root/('capacity_models.joblib' if ds=='XJTU' else 'kit_weights.joblib')
    target=lock['sha']['physical_weights'] if ds=='XJTU' else lock['weights_sha256']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==target
    fitted=joblib.load(path)
    if ds=='XJTU':
        f=fitted['prep']
        nys,reg=fitted['kernel']
        cols=f['cols']
        args=dict(med=f['median'],scale=f['scale'],centers=nys.components_,norm=nys.normalization_,gamma=nys.gamma)
    else:
        (cols,med,scale),kind,reg=fitted['physics']['wide_partial_ridge0.01']
        assert kind=='reg'
        args=dict(med=med,scale=scale)
    return cols,dict(**args,coef=reg.coef_,bias=reg.intercept_)


def prepare():
    dest=WORK/'regression'
    dest.mkdir(exist_ok=True)
    with zipfile.ZipFile(REF) as archive:
        schedule=pd.read_csv(archive.open('latency_observations.csv')).drop(columns='ms')
        schedule.to_csv(dest/'schedule.csv',index=False)
        for ds in ('KIT','XJTU'):
            cols,weights=params(ds)
            np.savez(dest/(ds+'_weights.npz'),**weights)
            old=OLD/'.pi-work/inputs'
            test=pd.read_csv(old/'KIT_features_test.csv.gz') if ds=='KIT' else pd.concat([pd.read_csv(p) for p in sorted(old.glob('XJTU_*.csv.gz'))])
            ref=pd.read_csv(WORK/'inputs/reg'/f'{ds}_predictions.csv.gz')
            existing=pd.read_csv(archive.open(ds+'_full_predictions.csv'))
            assert set(test.record)==set(ref.record)==set(existing.record)
            test=test.set_index('record').loc[ref.record]
            dev=pd.read_csv(WORK/'inputs/reg'/ds/'development.csv.gz').set_index('record')
            ids=schedule.loc[schedule.dataset==ds,'record'].unique().tolist()
            dev=dev.loc[ids]
            assert list(test.cell)==list(ref.cell) and len(ids)==4
            def raw(frame):
                return np.column_stack([frame.reindex(columns=cols).to_numpy(float),frame.draw_ah.to_numpy(float)]).astype('<f8')
            np.savez(dest/(ds+'_data.npz'),test=raw(test),dev=raw(dev),dev_ids=np.array(ids),test_ids=ref.record.to_numpy(str))
            ref[['record','cell','y_soc','y_soh','telemetry_baseline_soc','telemetry_baseline_soh']].to_csv(dest/(ds+'_reference.csv'),index=False)
            (dest/(ds+'_cols.json')).write_text(json.dumps(cols))


if __name__=='__main__':
    prepare()
