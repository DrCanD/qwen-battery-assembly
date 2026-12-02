"""Development-only paired SoC/SoH pilot. Inputs come from the verified pairing stage."""
import argparse
import csv
import hashlib
import json
import os
import re
import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

MODEL = 'Qwen/Qwen3-0.6B'
TARGETS = ['soc', 'soh']
# Same causal numeric evidence for every estimator. Retain three landmarks and availability.
FEATURE_NAMES = [
    f'{name}_sample_{i:02d}'
    for name in ('voltage_v', 'current_a', 'temperature_c')
    for i in range(24)
] + ['temperature_available', 'voltage_change_v', 'voltage_std_v',
     'current_mean_a', 'current_std_a', 'temperature_change_c']


def sha256(path):
    with open(path, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def atomic_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(tmp, path)


def cell_permissions(manifest_path, task):
    m = read_json(manifest_path)
    fc = Path(manifest_path).with_name('feature_contract.json')
    if (m['bundle_id'] != f'XJTU_{task}' or m['status'] != 'FROZEN'
            or m['split_unit'] != 'cell'
            or sha256(fc) != m['files_sha256']['feature_contract.json']
            or read_json(fc)['feature_names'] != FEATURE_NAMES):
        raise ValueError(f'Unexpected manifest or feature contract at {manifest_path}')
    return set(m['counts']['development_cells']), set(m['counts']['heldout_cells'])


def read_pairs(args):
    receipt_path = Path(args.replay_report or Path(args.pairs).with_name('replay_report.json'))
    receipt = read_json(receipt_path)
    expected = {task: read_json(path)['files_sha256']['dev.npz'] for task, path in
                [('soc', args.soc_manifest), ('soh', args.soh_manifest)]}
    if (receipt.get('status') != 'PASS' or receipt.get('test_npz_opened') is not False
            or receipt.get('aligned_sha256') != sha256(args.pairs)
            or receipt.get('dev_hashes') != expected):
        raise ValueError('No matching successful causal replay against both frozen dev bundles')
    s_dev, s_test = cell_permissions(args.soc_manifest, 'soc')
    h_dev, h_test = cell_permissions(args.soh_manifest, 'soh')
    fields = ['X_soc', 'X_soh', 'y_soc', 'y_soh', 'cell_id', 'record_id',
              't_soc_s', 't_soh_available_s', 'last_soc_input_s', 'last_soh_input_s',
              'dev_soc_row', 'dev_soh_row']
    with np.load(args.pairs, allow_pickle=False) as archive:
        p = {name: archive[name] for name in fields}
    n = len(p['cell_id'])
    if n != receipt.get('paired_windows') or n == 0 or any(len(v) != n for v in p.values()):
        raise ValueError('Empty or unequal paired arrays')
    if any(p[k].ndim != 1 for k in fields[2:]):
        raise ValueError('Paired metadata and targets must be one-dimensional')
    for name in ('X_soc', 'X_soh'):
        if p[name].shape != (n, 78) or not np.isfinite(p[name]).all():
            raise ValueError(f'Expected finite ordered (N,78) features in {name}')
    for name in ('y_soc', 'y_soh'):
        if not np.isfinite(p[name]).all() or np.any((p[name] < 0) | (p[name] > 1)):
            raise ValueError(f'Expected unscaled valid fractions in {name}')
    if any(not np.isfinite(p[k]).all() or np.any(p[k] < 0)
           for k in ['t_soc_s', 't_soh_available_s']):
        raise ValueError('Missing or invalid causal timestamps')
    for name, limit in [('last_soc_input_s', 't_soc_s'), ('last_soh_input_s', 't_soh_available_s')]:
        if not np.isfinite(p[name]).all() or (p[name] > p[limit]).any():
            raise ValueError('An observation exceeds its claimed availability time')
    if (p['t_soc_s'] < p['t_soh_available_s']).any():
        raise ValueError('SoH evidence was unavailable at one or more SoC endpoints')
    for k in ('cell_id', 'record_id'):
        if p[k].dtype.kind not in 'SU' or np.any(np.char.str_len(p[k]) == 0):
            raise ValueError(f'Invalid physical key {k}')
        p[k] = p[k].astype(str)
    cells = set(p['cell_id'])
    if (not cells <= (s_dev & h_dev)) or cells & (s_test | h_test):
        raise ValueError('Paired table includes cells outside both development partitions')
    return p


def key(seed, *items):
    text = json.dumps([seed, *items], separators=(',', ':'))
    return hashlib.sha256(text.encode()).digest()


def pilot_support(p, args):
    # Pick one target-independent endpoint per physical discharge. Check repeated health labels.
    by_record = {}
    for i, (cell, record) in enumerate(zip(p['cell_id'], p['record_id'])):
        by_record.setdefault((cell, record), []).append(i)
    per_cell = {}
    for (cell, record), indices in by_record.items():
        if np.ptp(p['y_soh'][indices]) > 1e-6:
            raise ValueError(f'Inconsistent cycle health label: {cell} {record}')
        endpoints = p['t_soc_s'][indices]
        if len(np.unique(endpoints)) != len(indices):
            raise ValueError(f'Ambiguous repeated endpoint: {cell} {record}')
        i = min(indices, key=lambda j: key(args.seed, cell, record, float(p['t_soc_s'][j])))
        per_cell.setdefault(cell, []).append(i)
    # Cell eligibility and split use counts and identifiers only.
    cells = sorted(c for c, rows in per_cell.items() if len(rows) >= args.min_records)
    if len(cells) < 3:
        raise ValueError('Need at least three eligible development cells')
    order = sorted(cells, key=lambda c: key(args.seed, 'validation', c))
    val_cells = set(order[:min(args.val_cells, len(cells) - 2)])
    selected = []
    for cell in cells:
        rows = sorted(per_cell[cell],
                      key=lambda i: key(args.seed, 'records', cell, p['record_id'][i]))
        selected.extend(rows[:args.records_per_cell])
    selected = np.array(selected)
    val = np.isin(p['cell_id'][selected], list(val_cells))
    return selected, ~val, val, sorted(val_cells), sorted(set(per_cell) - set(cells))


def compress(x):
    cols = [0, 11, 23, 24, 35, 47, 48, 59, 71, 72]
    # mV, mA, tenths of degC, unitless availability bit. Freeze precision across arms.
    return np.rint(x[:, cols] * np.array([1000]*6 + [10]*3 + [1])).astype(np.int64)


def predictions_for_readouts(x, y, tr, va, seed, project):
    scaler = StandardScaler().fit(x[tr])
    x = scaler.transform(x)
    if project:
        # PCA and all scaling use training cells only.
        d = min(24, len(x[tr]) - 1, x.shape[1])
        pca = PCA(n_components=d, random_state=seed, svd_solver='randomized').fit(x[tr])
        x = pca.transform(x)
        x = StandardScaler().fit(x[tr]).transform(x)
    sy = StandardScaler().fit(y[tr])
    z = sy.transform(y[tr])
    kw = dict(hidden_layer_sizes=(16,), activation='tanh', solver='adam',
              max_iter=180, learning_rate_init=0.003, batch_size=min(64, len(z)),
              alpha=0.01, tol=0, n_iter_no_change=181, shuffle=True, random_state=seed)
    # Two independent 16-wide trunks vs one 16-wide shared supervised trunk.
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', ConvergenceWarning)
        joint = MLPRegressor(**kw).fit(x[tr], z)
        both = joint.predict(x[va]).reshape(-1, 2)
        sep = np.column_stack([MLPRegressor(**kw).fit(x[tr], z[:, i]).predict(x[va])
                               for i in range(2)])
    return {'shared_head': sy.inverse_transform(both), 'single_heads': sy.inverse_transform(sep)}


def qwen_embeddings(x, args, report):
    import torch
    import transformers
    from huggingface_hub import HfApi
    from transformers import AutoModel, AutoTokenizer
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    batch_size = args.batch if device == 'cuda' else min(2, args.batch)
    if device == 'cpu':
        torch.set_num_threads(min(args.cpu_threads, os.cpu_count() or 1))
    revision = args.revision
    if not re.fullmatch('[0-9a-f]{40}', revision):
        revision = HfApi().model_info(MODEL, revision=revision).sha
    if not re.fullmatch('[0-9a-f]{40}', revision or ''):
        raise ValueError('Could not resolve an immutable Hugging Face model revision')
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    dtype = torch.float32
    if device == 'cuda':
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    report.update(model=MODEL, revision=revision, device=device, batch=batch_size,
                  gpu=torch.cuda.get_device_name(0) if device == 'cuda' else None,
                  cpu_threads=torch.get_num_threads(), dtype=str(dtype),
                  framework=transformers.__version__, torch=torch.__version__)
    print(f'Qwen {revision[:12]} device={device} dtype={dtype} batch={batch_size}', flush=True)
    prompt_header = ('Battery windows. Each gives first, middle, last voltage mV, current mA, '
                     'temperature 0.1C, then temperature availability. ')
    prompts = []
    for row in x:
        recent = ' '.join(map(str, row[:10]))
        early = ' '.join(map(str, row[10:]))
        prompts.append(f'{prompt_header}Recent [{recent}]. Early [{early}]. Battery state:')
    weights_id = json.dumps(report, sort_keys=True)
    cache_id = hashlib.sha256((weights_id + '\n' + '\n'.join(prompts)).encode()).hexdigest()
    cache = Path(args.out) / 'qwen_checkpoints' / cache_id
    cache.mkdir(exist_ok=True, parents=True)
    tk = model = None
    hidden = []
    started = time.monotonic()
    with torch.inference_mode():
        for first in range(0, len(x), batch_size):
            size = min(batch_size, len(x)-first)
            checkpoint = cache / f'{first:06d}.npz'
            if checkpoint.exists():
                with np.load(checkpoint, allow_pickle=False) as z:
                    chunk = z['hidden']
                if chunk.shape != (size, 1024) or not np.isfinite(chunk).all():
                    raise ValueError(f'Invalid Qwen checkpoint {checkpoint.name}')
            else:
                if model is None:
                    tk = AutoTokenizer.from_pretrained(MODEL, revision=revision)
                    tk.padding_side = 'right'
                    if tk.pad_token_id is None:
                        tk.pad_token = tk.eos_token
                    model = AutoModel.from_pretrained(MODEL, revision=revision, torch_dtype=dtype,
                                                      attn_implementation='eager').eval().to(device)
                batch = tk(prompts[first:first+size], padding=True, truncation=False,
                           return_tensors='pt').to(device)
                states = model(input_ids=batch.input_ids, attention_mask=batch.attention_mask,
                               use_cache=False).last_hidden_state
                ends = batch.attention_mask.sum(dim=1) - 1
                last = states[torch.arange(len(ends), device=states.device), ends]
                chunk = last.float().cpu().numpy()
                if chunk.shape != (size, 1024) or not np.isfinite(chunk).all():
                    raise ValueError('Qwen generated invalid hidden states')
                tmp = checkpoint.with_suffix('.tmp')
                with tmp.open('wb') as stream:
                    np.savez(stream, hidden=chunk)
                os.replace(tmp, checkpoint)
            hidden.append(chunk)
            if first % (batch_size * 4) == 0 or first + size >= len(x):
                print(f'Qwen windows {first+size}/{len(x)} elapsed {time.monotonic()-started:.0f}s', flush=True)
    result = np.concatenate(hidden)
    if not np.isfinite(result).all():
        raise ValueError('Qwen generated non-finite features')
    return result


def prediction_metrics(y, pred, cells):
    if pred.shape != y.shape or not np.isfinite(pred).all():
        raise ValueError('Invalid prediction array')
    errors = 100.0 * (pred - y)
    by_cell = {}
    for cell in sorted(set(cells)):
        e = errors[cells == cell]
        by_cell[cell] = {name: {'mae_pp': float(np.mean(abs(e[:, i]))),
                                'rmse_pp': float(np.sqrt(np.mean(e[:, i]**2)))}
                         for i, name in enumerate(TARGETS)}
    summary = {name: {metric: float(np.mean([r[name][metric] for r in by_cell.values()]))
                      for metric in ('mae_pp', 'rmse_pp')} for name in TARGETS}
    return {'macro_cell': summary, 'by_cell': by_cell}


def run(args):
    from sklearn import __version__ as sklearn_version
    start = time.monotonic()
    out = Path(args.out)
    out.mkdir(exist_ok=True, parents=True)
    p = read_pairs(args)
    sel, tr, va, val_cells, excluded = pilot_support(p, args)
    x = np.concatenate([compress(p['X_soc'][sel]), compress(p['X_soh'][sel])], axis=1)
    y = np.column_stack([p['y_soc'][sel], p['y_soh'][sel]])
    cells = p['cell_id'][sel]
    if set(cells[tr]) & set(cells[va]):
        raise ValueError('Physical cells cross development folds')
    print(f'Development screen: {tr.sum()} train windows, {va.sum()} validation windows '
          f'in {len(val_cells)} cells', flush=True)
    pred = {'train_median': np.repeat(np.median(y[tr], axis=0)[None, :], va.sum(), axis=0)}
    pred['numeric_trees'] = np.column_stack([
        ExtraTreesRegressor(n_estimators=96, min_samples_leaf=2, random_state=args.seed,
                            n_jobs=1).fit(x[tr], y[tr, i]).predict(x[va]) for i in range(2)])
    for name, value in predictions_for_readouts(x, y, tr, va, args.seed, False).items():
        pred[f'numeric_{name}'] = value
    report = {'stage': 'paired_development_screen', 'targets_in_order': TARGETS,
              'unit': 'percentage points; one window per distinct discharge record',
              'seed': args.seed, 'n_train': int(tr.sum()), 'n_validation': int(va.sum()),
              'train_cells': sorted(set(cells[tr])), 'validation_cells': val_cells,
              'excluded_insufficient_records': excluded, 'pairs_sha256': sha256(args.pairs),
              'soc_manifest_sha256': sha256(args.soc_manifest),
              'soh_manifest_sha256': sha256(args.soh_manifest),
              'numpy': np.__version__, 'sklearn': sklearn_version,
              'records_per_cell_cap': args.records_per_cell,
              'min_records_per_cell': args.min_records, 'qwen': {'status': 'pending'}}
    def save():
        report['metrics'] = {model: prediction_metrics(y[va], yp, cells[va]) for model, yp in pred.items()}
        report['elapsed_seconds'] = round(time.monotonic() - start, 3)
        with (out/'predictions.csv.tmp').open('w', newline='') as handle:
            w = csv.writer(handle)
            w.writerow(['cell_id', 'record_id', 't_soc_s', 't_soh_available_s', 'true_soc',
                        'true_soh', 'model', 'pred_soc', 'pred_soh'])
            for model, yp in pred.items():
                for i, j in enumerate(sel[va]):
                    w.writerow([p['cell_id'][j], p['record_id'][j], p['t_soc_s'][j],
                                p['t_soh_available_s'][j], *y[va][i], model, *yp[i]])
        os.replace(out/'predictions.csv.tmp', out/'predictions.csv')
        atomic_json(out/'pilot_report.json', report)
    save()
    print('Numeric baselines saved.', flush=True)
    if args.qwen:
        try:
            embeddings = qwen_embeddings(x, args, report['qwen'])
            results = predictions_for_readouts(embeddings, y, tr, va, args.seed, True)
            pred.update({f'qwen_frozen_{k}': v for k, v in results.items()})
            report['qwen']['status'] = 'complete'
        except Exception as exc:
            report['qwen'].update(status='failed', error=f'{type(exc).__name__}: {exc}')
            print(f"Qwen stage failed: {report['qwen']['error']}", flush=True)
    else:
        report['qwen']['status'] = 'not_requested'
    save()
    for model, scores in report['metrics'].items():
        print(model, scores['macro_cell'], flush=True)
    return report


def arguments():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--pairs', required=True)
    ap.add_argument('--replay-report', help='Defaults to replay_report.json beside aligned NPZ')
    ap.add_argument('--soc-manifest', required=True)
    ap.add_argument('--soh-manifest', required=True)
    ap.add_argument('--out', '--out-dir', required=True)
    ap.add_argument('--seed', type=int, default=261129)
    ap.add_argument('--val-cells', type=int, default=2, choices=[1, 2])
    ap.add_argument('--records-per-cell', type=int, default=64)
    ap.add_argument('--min-records', type=int, default=4)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--cpu-threads', type=int, default=4)
    ap.add_argument('--revision', default='main')
    ap.add_argument('--qwen', action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()
    if not (2 <= args.min_records <= args.records_per_cell) or min(args.batch, args.cpu_threads) < 1:
        ap.error('Require 2 <= min-records <= records-per-cell and batch >= 1')
    return args


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        run(arguments())
