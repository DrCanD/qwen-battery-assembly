from pathlib import Path
import argparse
import io
import json
import zipfile
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
AREA=ROOT/'oxford'
OUT=ROOT.parent/'outputs'
NOM=.740

def score(output=OUT, inputs=AREA, protocol=OUT/'04_aktarim_protokolu.json'):
    p=json.loads(protocol.read_text(encoding='utf8'))
    lib=pd.read_csv(inputs/'records.csv').merge(pd.read_csv(output/'04_pi_kapasite.csv'),on=['record','cell','split'],validate='one_to_one')
    assert len(lib)==len(pd.read_csv(inputs/'records.csv'))
    support=lib.set_index('record').loc[p['nested_support_record_order']]
    test=lib[lib.split=='test']
    assert set(test.cell)==set(p['test_cells']) and set(support.cell).isdisjoint(test.cell)
    offsets=[]
    for budget in p['target_capacity_budgets']:
        cal=support.iloc[:budget]
        for method in ['qwen','regression']:
            shift=(cal.measured_ah/NOM-cal[method+'_ratio']).mean() if budget else 0.
            offsets.append(dict(budget=budget,method=method,offset_ratio=shift,support_records='|'.join(cal.index)))
    pd.DataFrame(offsets).to_csv(output/'04_kalibrasyon.csv',index=False)
    rows=[]
    with zipfile.ZipFile(output/'04_aktarim_ham_soc.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as archive:
        for r in test.itertuples():
            with np.load(inputs/f'{r.index:03d}.npz') as f:
                t,draw=f['t'],f['draw']
            # Include exactly 300 seconds and the true final sample in time integration.
            keep=t>300
            q=np.r_[np.interp(300,t,draw),draw[keep]]
            t=np.r_[300.,t[keep]]
            y=1-q/r.measured_ah
            truth=r.measured_ah/NOM
            data=dict(time_s=t,draw_ah=q,ref_soc=y)
            for spec in offsets:
                m=spec['method']
                h=getattr(r,m+'_ratio')+spec['offset_ratio']
                pred=np.clip(1-q/(NOM*np.clip(h,.1,1.4)),0,1)
                err=(pred-y)*100
                ae=np.trapezoid(np.abs(err),t)/(t[-1]-t[0])
                rows.append(dict(record=r.record,cell=r.cell,budget=spec['budget'],method=m,
                      measured_ah=r.measured_ah,predicted_ah=NOM*h,y_soh=truth,pred_soh=h,
                      soh_ae_pp=100*abs(h-truth),soc_mae_pp=ae,final_soc_err_pp=err[-1]))
                data[m+'_B'+str(spec['budget'])]=pred.astype(np.float64)
            raw=io.BytesIO()
            np.savez(raw,**data)
            archive.writestr(r.record+'.npz',raw.getvalue())
    df=pd.DataFrame(rows)
    df.to_csv(output/'04_aktarim_kayitlari.csv',index=False)
    cells=df.groupby(['budget','cell','method'],as_index=False).agg(records=('record','count'),soc_mae_pp=('soc_mae_pp','mean'),soh_mae_pp=('soh_ae_pp','mean'))
    cells.to_csv(output/'04_aktarim_hucreleri.csv',index=False)
    summary=cells.groupby(['budget','method'],as_index=False)[['soc_mae_pp','soh_mae_pp']].mean()
    summary.to_csv(output/'04_aktarim_ozeti.csv',index=False)
    print(summary.to_string(index=False))
    print('Test records:',len(test),'Cells:',test.cell.nunique(),flush=True)

if __name__=='__main__':
    parser = argparse.ArgumentParser(description="Apply the frozen Oxford calibration budgets to a completed board run.")
    parser.add_argument("run_directory", nargs="?", type=Path, default=OUT, help="Directory containing 04_pi_kapasite.csv")
    parser.add_argument("--inputs", type=Path, default=AREA, help="Prepared Oxford trajectory directory")
    parser.add_argument("--protocol", type=Path, default=OUT/'04_aktarim_protokolu.json', help="Frozen Oxford protocol JSON")
    args = parser.parse_args()
    score(args.run_directory, args.inputs, args.protocol)
