from pathlib import Path
import ast
import hashlib
import json
import sys
import numpy as np
import pandas as pd

WORK = Path(__file__).resolve().parent
OLD = WORK.parents[1]/'colab_sources/assembly'
LAB = WORK.parents[1]/'data_adapters'
sys.path[:0] = [str(OLD), str(LAB/'adapters'), str(LAB)]
import xjtu_causal_features as cf
import sodium_wang
import drive_soc
import features as original_windows


def definitions(path, names, **env):
    parsed = ast.parse(path.read_text(encoding='utf8'))
    parsed.body = [n for n in parsed.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert {n.name for n in parsed.body} == set(names)
    exec(compile(parsed, str(path), 'exec'), env)
    return env


def wire(rows):
    env = definitions(OLD/'xjtu_qwen_capacity.py', ['numeric_groups','units','groups'], np=np)
    parts = env['numeric_groups'](pd.DataFrame(rows), env['groups']())
    return np.column_stack([*parts, np.zeros(len(rows))]).astype('<f4')


def wang_history(frame, rec):
    k = rec['metadata']['preceding_charge_step']
    part = frame[frame['Step Index']==k]
    t = part['Test Time (s)'].to_numpy()
    charge = dict(t_s=t-t[0], voltage_v=part['Voltage (V)'].to_numpy(),
                  current_a=-part['Current (A)'].to_numpy(), temperature_c=part['Aux_Temperature_1 (C)'].to_numpy())
    fields = cf.charge_signature([charge])
    rest = frame[frame['Step Index']==k+1]
    if len(rest) and np.max(np.abs(rest['Current (A)']))<.045:
        tt = rest['Test Time (s)'].to_numpy()
        tt = tt-tt[0]
        vv = rest['Voltage (V)'].to_numpy()
        fields.update(c_rest_v0=vv[0],c_rest_end_v=vv[-1],c_rest_s=tt[-1])
        for s in (10,30,60,120,300):
            if tt[-1]>=s:
                fields[f'c_rest_v{s}']=vv[np.searchsorted(tt,s,side='right')-1]
    return fields


def prepare():
    audit = json.loads((WORK/'source_audits.json').read_text())
    dest = WORK/'dynamic'
    dest.mkdir(exist_ok=True)
    entries, inputs = [], []
    for ds in ('tu', 'wang'):
        root=WORK/'inputs'/ds
        m=json.loads((root/'bundle/manifest.json').read_text())
        for f in ['dev.npz','test.npz','feature_contract.json','preparation_audit.json']:
            assert cf.digest(root/'bundle'/f)==m['files_sha256'][f]
        z=np.load(root/'bundle/test.npz',allow_pickle=False)
        zd=np.load(root/'bundle/dev.npz',allow_pickle=False)
        assert not set(z['cell_id']) & set(zd['cell_id'])
        if ds=='tu':
            assert set(z['cell_id'])=={'NMC069'} and set(zd['cell_id'])=={'NMC063','NMC068'}
        expected=set(z['record_id'])
        for path in sorted(root.glob('*.[cC][sS][vV]')):
            digest=cf.digest(path)
            if ds=='wang':
                pin=next(p for p in audit['wang'] if Path(p['member']).name==path.name)
                assert digest==pin['source_sha256']
                frame=sodium_wang.read_frame(path)
                records=sodium_wang.records_from_frame(frame,pin['member'],digest,{})
            else:
                pin=next(p for p in audit['tuberlin'] if Path(p['source']).name==path.name)
                assert digest==pin['source_sha256']
                records=[drive_soc.tu_record_from_arrays(pd.read_csv(path),path)]
            for rec in records:
                rid=rec['record_id']
                if rid not in expected:
                    if ds=='wang' and rec['metadata']['source_profile']=='calibration_0p2C':
                        continue
                    assert rid in zd['record_id']
                bundle=z if rid in expected else zd
                mask=bundle['record_id']==rid
                n=int(mask.sum())
                wins=list(original_windows.soc_windows(rec,max_windows=128))
                assert len(wins)==n,(rid,len(wins),n)
                xx,yy,_=zip(*wins)
                np.testing.assert_allclose(xx,bundle['X'][mask],rtol=1e-6,atol=1e-5)
                np.testing.assert_allclose(yy,bundle['y'][mask],rtol=1e-7,atol=1e-7)
                if rid not in expected:
                    continue
                t,v,i,temp=(rec[k] for k in ['t_s','voltage_v','current_a','temperature_c'])
                q=cf.cumulative(t,i)
                ref=rec['metadata']['soc_reference']
                assert ref['initial_soc']==1 and abs(ref['values'][0]-1)<1e-7
                prefix=t<=300
                fields=cf.prefix_signature(t[prefix],v[prefix],i[prefix],temp[prefix],q[prefix],300)
                fields.update(wang_history(frame,rec) if ds=='wang' else cf.charge_signature([]))
                idx=len(entries)
                np.savez(dest/f'{idx:02d}.npz',t=t,q=q,y=ref['values'])
                entries.append(dict(index=idx,record=rid,group=('TU Berlin' if ds=='tu' else 'Wang darbe' if 'pulse' in rid else 'Wang sürüş'),
                                    cell=rec['cell_id'],nominal=rec['nominal_capacity_ah'],verified_initial=ref['initial_soc'],condition=rec['condition'],
                                    windows=n,samples=len(t),duration_s=t[-1],raw_sha256=digest))
                inputs.append(fields)
        assert expected.issubset({e['record'] for e in entries})
    assert len(entries)==43 and len({e['record'] for e in entries})==43
    x=wire(inputs)
    assert x.shape==(43,215) and np.isfinite(x).all()
    np.repeat(x,2,axis=0).tofile(dest/'paired.f32')
    pd.DataFrame(entries).to_csv(dest/'records.csv',index=False)
    print('Validated',len(entries),'test records,',sum(e['windows'] for e in entries),'held-out windows',flush=True)


if __name__=='__main__':
    prepare()
