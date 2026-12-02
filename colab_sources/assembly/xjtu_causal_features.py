"""Chronological telemetry and independent label checks for the frozen XJTU cohort."""
import argparse
import hashlib
import importlib.util
import json
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd


RESEARCH = Path('/content/drive/MyDrive/Research')
SOURCE = RESEARCH / 'AKIDA_All_Datasets_20261026'
PROJECT = RESEARCH / 'Qwen_Batarya_SoC_SoH'
GOAL = PROJECT / 'runs/XJTU_iki_hedef_bir_puan_v1'
PILOT = PROJECT / 'runs/XJTU_pilot_v1'
RAW = Path('/content/drive/MyDrive/MAGNET_Study/Data/XJTU battery dataset')
SEED = 261129
MANIFEST = {'soc': '8250ee9205057b51c2e1c9595c7ebb64789817868b69805473c64e0943260ec4',
            'soh': 'e6858644fdc264bb0dd5cd0f203c22e95efaae5ac915ca051e1e262c021066d8'}


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def readj(path):
    return json.loads(path.read_text(encoding='utf8'))


def savej(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf8')
    tmp.replace(path)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def cumulative(t, i):
    return np.r_[0., np.cumsum(np.diff(t) * (i[1:] + i[:-1]) * .5 / 3600.)]


def charge_signature(parts):
    # Summaries cover partial CC voltage intervals and partial CV current intervals.
    # There is no start-to-finish duration or full-charge integral in the model.
    if not parts:
        return {'c_available': 0.}
    tt, qq, vv, ii, temp = [], [], [], [], []
    toff = qoff = 0.
    for r in parts:
        t, v, i, temp_c = [r[k] for k in ('t_s', 'voltage_v', 'current_a', 'temperature_c')]
        if len(t) < 2 or not np.isfinite(np.r_[t, v, i]).all() or np.any(np.diff(t) < 0):
            continue
        q = cumulative(t, -i)
        tt.append(t + toff)
        qq.append(q + qoff)
        vv.append(v)
        ii.append(-i)
        temp.append(temp_c)
        toff += t[-1]
        qoff += q[-1]
    if not tt:
        return {'c_available': 0.}
    t, q, v, i, temp = map(np.concatenate, (tt, qq, vv, ii, temp))
    out = {'c_available': 1., 'c_cc_a': np.quantile(i, .85), 'c_final_v': v[-1],
           'c_final_i': i[-1], 'c_final_temp': temp[-1]}
    # A crossing bracket must lie inside a single recorded step. If charging
    # starts above a threshold, that landmark is unobserved.
    thresholds = [3.55, 3.65, 3.70, 3.75, 3.80, 3.85, 3.90, 3.95, 4.00, 4.05, 4.10, 4.15, 4.18]
    hits = {}
    step_start = set(np.cumsum([len(a) for a in tt])[:-1])
    for level in thresholds:
        cross = np.flatnonzero((v[:-1] < level) & (v[1:] >= level)) + 1
        for j in cross:
            if j in step_start:
                continue
            f = (level - v[j-1]) / (v[j] - v[j-1])
            hits[level] = (t[j-1] + f*(t[j]-t[j-1]), q[j-1] + f*(q[j]-q[j-1]))
            break
    ranges = list(zip(thresholds[:-1], thresholds[1:])) + [
        (3.65, 3.95), (3.70, 4.05), (3.75, 4.10), (3.80, 4.15), (3.85, 4.18)]
    for lo, hi in ranges:
        if lo in hits and hi in hits and hits[hi][0] > hits[lo][0]:
            name = f'c_{round(100*lo)}_{round(100*hi)}'
            out[name+'_q'] = hits[hi][1] - hits[lo][1]
            out[name+'_s'] = hits[hi][0] - hits[lo][0]
    high_v = np.flatnonzero(v >= 4.185)
    cv = {}
    if high_v.size:
        begin = int(high_v[0])
        for level in [2., 1.5, 1.0, .75, .5, .35, .25, .18, .15]:
            ix = np.flatnonzero((i[begin:-1] > level) & (i[begin+1:] <= level)
                                & (v[begin+1:] >= 4.17)) + begin + 1
            if ix.size:
                j = int(ix[0])
                if j in step_start:
                    continue
                f = (i[j-1]-level)/(i[j-1]-i[j])
                cv[level] = (t[j-1]+f*(t[j]-t[j-1]), q[j-1]+f*(q[j]-q[j-1]))
        for high, low in [(2., 1.), (1.5,.5), (1., .5), (.75, .35), (.5,.25), (.35,.18), (.25,.15), (1.,.18)]:
            if high in cv and low in cv:
                k = f'c_cv_{round(100*high)}_{round(100*low)}'
                out[k+'_s'] = cv[low][0]-cv[high][0]
                out[k+'_q'] = cv[low][1]-cv[high][1]
    return out


def prefix_signature(t, v, i, temp, q, stop):
    times = np.array([0, 1, 3, 5, 10, 20, 30, 45, 60, 90, 120, 150, 180, 210, 240, 270, 300])
    ids = np.searchsorted(t, times, side='right')-1
    if stop < 300 or t[ids[-1]] > stop:
        raise ValueError('Incomplete 300-second input prefix')
    result = {}
    for s, j in zip(times, ids):
        result[f'p_v{s}'] = v[j]
        result[f'p_i{s}'] = i[j]
    for s, j in zip(times[[0,8,12,16]], ids[[0,8,12,16]]):
        result[f'p_temp{s}'] = temp[j]
        result[f'p_q{s}'] = q[j]
    result['p_dv10_300'] = v[ids[4]]-v[ids[-1]]
    result['p_dv60_300'] = v[ids[8]]-v[ids[-1]]
    return result


def canonical(p, pilot):
    grouped = {}
    for j, rid in enumerate(p['record_id']):
        grouped.setdefault(str(rid), []).append(j)
    cell = str(p['cell_id'][0])
    return {rid: min(rows, key=lambda j: pilot.key(SEED, cell, rid, float(p['t_soc_s'][j])))
            for rid, rows in grouped.items()}


def extract_cell(source, pairs, frozen_hash, adapter, pilot):
    path = Path(source['path'])
    if digest(path) != frozen_hash:
        raise ValueError(f'Raw hash differs: {path}')
    with np.load(pairs, allow_pickle=False) as z:
        p = {k:z[k] for k in z.files}
    rows = canonical(p, pilot)
    basic = np.column_stack([pilot.compress(p['X_soc']), pilot.compress(p['X_soh'])])
    c_id = source['cell_id']
    result, history, charges, rest = [], {}, [], {}
    current_cycle = None
    worst_soc = worst_soh = 0.
    for rec in adapter.iter_records(path, batch=source['batch'], cell_id=c_id):
        m = rec['metadata']
        cycle, kind, rid = m['source_cycle_index'], m['step_kind'], rec['record_id']
        if current_cycle != cycle:
            charges, rest, current_cycle = [], {}, cycle
        if kind == 'charge':
            charges.append(rec)
            rest = {}
            continue
        if kind == 'rest':
            if charges and len(rec['t_s']):
                rest = {'c_rest_v0':rec['voltage_v'][0], 'c_rest_end_v':rec['voltage_v'][-1],
                        'c_rest_s':rec['t_s'][-1]}
                for s in [10, 30, 60, 120, 300]:
                    if rec['t_s'][-1] >= s:
                        rest[f'c_rest_v{s}'] = rec['voltage_v'][np.searchsorted(rec['t_s'],s,'right')-1]
            continue
        ref = m['reference_candidate']
        proc = ref['procedure']
        past = history.get(proc, [])
        if rid in rows:
            j = rows[rid]
            end = p['t_soc_s'][j]
            t, v, i, temp = [rec[k] for k in ('t_s','voltage_v','current_a','temperature_c')]
            k = int(np.searchsorted(t,end))
            if k >= len(t) or abs(t[k]-end)>1e-8 or not ref['complete']:
                raise ValueError(f'Raw endpoint mismatch: {rid}')
            q = cumulative(t,i)
            y_s, y_h = p['y_soc'][j], p['y_soh'][j]
            ys_err = abs(1-q[k]/q[-1]-y_s)
            yh_err = abs(q[-1]/rec['nominal_capacity_ah']-y_h)
            worst_soc, worst_soh = max(worst_soc,ys_err), max(worst_soh,yh_err)
            if max(ys_err,yh_err)>2e-7:
                raise ValueError(f'Reference disagreement: {rid}, {ys_err}, {yh_err}')
            if charges and charges[-1]['record_id'] != ref['initial_full_charge_record']:
                raise ValueError(f'Charge evidence mismatch: {rid}')
            ch = charge_signature(charges)
            grid = np.arange(300., t[-1]+1e-8, 60.)
            grid_q = q[np.searchsorted(t,grid,side='right')-1]
            row = dict(cell=c_id, batch=int(source['batch']), record=rid, cycle=cycle, time=end,
                       y_soc=y_s, y_soh=y_h, draw_ah=q[k], grid_n=len(grid_q),
                       grid_mean_ah=grid_q.mean(), grid_mean_ah2=np.mean(grid_q**2),
                       grid_first_s=grid[0], grid_last_s=grid[-1],
                       previous_ref_soh=past[-1][1] if past else np.nan,
                       previous2_ref_soh=past[-2][1] if len(past)>1 else np.nan,
                       previous_ref_gap=cycle-past[-1][0] if past else np.nan)
            row.update(ch)
            row.update(rest)
            row.update(prefix_signature(t,v,i,temp,q,end))
            for l,z in enumerate(basic[j]):
                row[f'b_{l:02d}'] = int(z)
            for tag, key in [('end','X_soc'),('early','X_soh')]:
                for l,z in enumerate(p[key][j,:73]):
                    row[f'w_{tag}_{l:02d}'] = float(z)
            result.append(row)
        # Past-reference baseline may learn from a qualified, finished reference
        # only after the current record prediction. Main features exclude this.
        if ref['complete']:
            history.setdefault(proc,[]).append((cycle,ref['capacity_ah']/rec['nominal_capacity_ah']))
        charges, rest = [], {}
    if len(result) != len(rows):
        raise ValueError(f'Incomplete canonical records for {c_id}: {len(result)}/{len(rows)}')
    df = pd.DataFrame(result)
    return df, {'cell':c_id, 'n':len(df), 'charge':int(df.c_available.sum()),
                'prior_reference':int(df.previous_ref_soh.notna().sum()),
                'soc_abs_check':worst_soc,'soh_abs_check':worst_soh,
                'grid_points':int(df.grid_n.sum())}


def main(split):
    manifests = {}
    for task, expected in MANIFEST.items():
        file = SOURCE/'final_evaluation_v1/bundles'/f'XJTU_{task}'/'manifest.json'
        if digest(file) != expected:
            raise ValueError(f'Frozen {task} manifest differs')
        manifests[task] = readj(file)
    m = manifests['soc']
    development, heldout = (set(m['counts'][s]) for s in ('development_cells','heldout_cells'))
    assert len(development)==49 and len(heldout)==6 and development.isdisjoint(heldout)
    if split=='test' and not (GOAL/'model_lock.json').exists():
        raise ValueError('Test extraction needs locked development selection')
    selected = development if split=='dev' else heldout
    expected_raw = {x['cell_id']:x['source_sha256'] for x in m['source_metadata']['source_qualification']}
    pilot = load_module('original_pilot','/content/xjtu_pilot_stage.py')
    pairs_dir = GOAL/f'replay_{split}'/'cells'
    output = GOAL/f'features_{split}'
    output.mkdir(parents=True,exist_ok=True)
    codehash = digest(__file__)
    pilot_cells = readj(PILOT/'pilot/pilot_report.json')['validation_cells']
    with tempfile.TemporaryDirectory() as folder, zipfile.ZipFile(SOURCE/'new_sources_batch1_v3.zip') as archive:
        adapter_path = Path(archive.extract('adapters/xjtu.py',folder))
        assert digest(adapter_path)==m['source_metadata']['source_code_sha256']['adapter.py']
        adapter = load_module('original_xjtu',adapter_path)
        src = json.loads(archive.read('remote_source_plan.json'))['families']['XJTU']['files']
        jobs = {s['cell_id']:s for s in src if s['cell_id'] in selected}
        assert set(jobs)==selected
        done = {}
        while len(done)<len(jobs):
            progressed = False
            for cell in sorted(jobs,key=lambda c:(c not in pilot_cells,c)):
                if cell in done:
                    continue
                dest, receipt = output/(cell+'.csv.gz'), output/(cell+'.json')
                pairs, pair_receipt = pairs_dir/(cell+'.npz'), pairs_dir/(cell+'.json')
                if not pair_receipt.exists() or not pairs.exists():
                    continue
                phash=readj(pair_receipt)['npz_sha256']
                identity = {'code':codehash,'pairs':phash,'raw':expected_raw[cell]}
                if receipt.exists() and dest.exists():
                    d=readj(receipt)
                    if d['identity']==identity and digest(dest)==d['table_sha256']:
                        done[cell] = d['audit']
                        continue
                assert digest(pairs)==phash
                print('FEATURE_START',len(done)+1,cell,flush=True)
                d, audit = extract_cell(jobs[cell],pairs,expected_raw[cell],adapter,pilot)
                temp = dest.with_suffix('.partial')
                d.to_csv(temp,index=False,compression='gzip',float_format='%.12g')
                temp.replace(dest)
                savej(receipt,{'identity':identity,'table_sha256':digest(dest),'audit':audit})
                print('FEATURE_PASS',json.dumps(audit),flush=True)
                done[cell] = audit
                progressed = True
            if len(done)<len(jobs) and not progressed:
                status_path = GOAL/f'replay_{split}'/'replay_report.json'
                if status_path.exists() and readj(status_path).get('status')=='FAILED':
                    raise RuntimeError(readj(status_path).get('error','Upstream replay failed'))
                time.sleep(8)
    savej(output/'audit.json', {'split':split,'code':codehash,'cells':done,
                                'count':sum(d['n'] for d in done.values())})
    print('FEATURES_COMPLETE',split,len(done),sum(d['n'] for d in done.values()),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split',choices=['dev','test'],default='dev')
    main(parser.parse_args().split)
