from pathlib import Path
import argparse
import io
import json
import zipfile
import numpy as np
import pandas as pd

parser = argparse.ArgumentParser(description="Check paired SoC trajectories and score a completed dynamic run.")
parser.add_argument("run_directory", nargs="?", type=Path, default=Path(__file__).resolve().parent.parent/'outputs',
                    help="Directory containing the fresh drive outputs, including 01_dinamik_ham.zip")
out=parser.parse_args().run_directory
md=pd.read_csv(out/'01_dinamik_kapasite.csv')
d=pd.read_csv(out/'01_dinamik_kayit_hatalari.csv')
assert len(md)==43 and len(d)==43*2*2*2*4
with zipfile.ZipFile(out/'01_dinamik_ham.zip') as z:
    max_raw_delta=0
    for r in md.itertuples():
        with np.load(io.BytesIO(z.read(f'{r.index:02d}.npz'))) as f:
            assert len(f['time_s'])==r.samples
            for method in ['Qwen','Coulomb']:
                a=f[method+'_nominal_start_raw']
                b=f[method+'_minus2_start_raw']
                max_raw_delta=max(max_raw_delta,float(np.max(np.abs(100*(b-a)+2))))
                np.testing.assert_array_equal(np.clip(b,0,1),f[method+'_minus2_start'])
                np.testing.assert_array_equal(np.clip(a,0,1),f[method+'_nominal_start'])
    assert max_raw_delta<1e-10,max_raw_delta
group=['group','method','start_shift_pp','state','section']
d['mse']=d.rmse**2
cell=d.groupby(group+['cell'],as_index=False).agg(records=('record','size'),mae=('mae','mean'),mse=('mse','mean'),
                                bias=('bias','mean'),end_error_pp=('end_error_pp','mean'),valid_endpoints=('end_error_pp','count'),
                                paired_end_difference_pp=('paired_end_difference_pp','mean'),last_valid_error_pp=('last_valid_error_pp','mean'),coverage=('coverage','mean'))
summary=cell.groupby(group,as_index=False).agg(cells=('cell','size'),records=('records','sum'),mae=('mae','mean'),mse=('mse','mean'),bias=('bias','mean'),
                        end_error_pp=('end_error_pp','mean'),valid_endpoints=('valid_endpoints','sum'),paired_end_difference_pp=('paired_end_difference_pp','mean'),
                        last_valid_error_pp=('last_valid_error_pp','mean'),coverage=('coverage','mean'))
summary['rmse']=np.sqrt(summary.pop('mse'))
summary.to_csv(out/'01_dinamik_ozet.csv',index=False)
print('Raw paired difference is -2 pp across all timestamps. Max deviation',max_raw_delta)
print(summary[(summary.state=='bounded')&(summary.section=='all')].to_string(index=False))
