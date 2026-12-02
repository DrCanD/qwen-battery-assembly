"""Compare numeric inputs to the original XJTU frozen-text Qwen on the same cells."""

import csv
import hashlib
import importlib.util
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from sklearn.ensemble import ExtraTreesRegressor
from torch import nn
from torch.nn import functional as F


SEED = 261129
STEPS = 200
BATCH = 32
LOW_RANK = 8
MODEL_ID = 'Qwen/Qwen3-0.6B'
REVISION = 'c1899de289a04d12100db370d81485cdf75e47ca'
DRIVE = Path('/content/drive/MyDrive/Research')
PARENT = DRIVE / 'Qwen_Batarya_SoC_SoH/runs/XJTU_pilot_v1'
BUNDLES = DRIVE / 'AKIDA_All_Datasets_20261026/final_evaluation_v1/bundles'


def save_json(path, data):
    temp = path.with_suffix('.json.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def load_pilot():
    path = Path('/content/xjtu_pilot_stage.py')
    spec = importlib.util.spec_from_file_location('original_xjtu_pilot', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepare(pilot):
    args = SimpleNamespace(pairs=PARENT / 'replay/aligned_dev.npz', replay_report=None,
                           soc_manifest=BUNDLES / 'XJTU_soc/manifest.json',
                           soh_manifest=BUNDLES / 'XJTU_soh/manifest.json', seed=SEED,
                           records_per_cell=16, val_cells=2, min_records=4)
    p = pilot.read_pairs(args)
    old_report = json.loads((PARENT / 'pilot/pilot_report.json').read_text())
    assert old_report['qwen']['status'] == 'complete' and old_report['qwen']['revision'] == REVISION
    selected, train_mask, val_mask, val_cells, _ = pilot.pilot_support(p, args)
    small = selected[train_mask]
    fixed = selected[val_mask]
    train_cells = sorted(set(p['cell_id'][small]))
    assert train_cells == old_report['train_cells'] and val_cells == old_report['validation_cells']
    assert len(small) == old_report['n_train'] and len(fixed) == old_report['n_validation']
    assert set(train_cells).isdisjoint(val_cells)
    full_train = np.flatnonzero(np.isin(p['cell_id'], train_cells))
    full_val = np.flatnonzero(np.isin(p['cell_id'], val_cells))
    assert not np.intersect1d(full_train, full_val).size
    groups = {}
    for i in full_val:
        groups.setdefault((p['cell_id'][i], p['record_id'][i]), []).append(i)
    canonical = np.array([min(v, key=lambda i: pilot.key(SEED, c, r, float(p['t_soc_s'][i])))
                          for (c, r), v in groups.items()])
    assert set(fixed) <= set(canonical)
    with (PARENT / 'pilot/predictions.csv').open() as stream:
        old = [r for r in csv.DictReader(stream) if r['model'] == 'qwen_frozen_shared_head']
    lookup = {(r['cell_id'], r['record_id'], float(r['t_soc_s'])): r for r in old}
    assert len(lookup) == len(fixed)
    x = np.column_stack([pilot.compress(p['X_soc']), pilot.compress(p['X_soh'])]).astype(np.float32)
    y = np.column_stack([p['y_soc'], p['y_soh']])
    original_pred = []
    for i in fixed:
        r = lookup[(p['cell_id'][i], p['record_id'][i], float(p['t_soc_s'][i]))]
        np.testing.assert_allclose(y[i], [float(r['true_soc']), float(r['true_soh'])], atol=1e-7, rtol=0)
        original_pred.append([float(r['pred_soc']), float(r['pred_soh'])])
    return p, x, y, small, full_train, fixed, canonical, np.asarray(original_pred), old_report


def training_weights(p, ix):
    # The total weight of each physical cell is equal; so is each discharge within a cell.
    groups = {}
    for j, i in enumerate(ix):
        groups.setdefault(str(p['cell_id'][i]), {}).setdefault(str(p['record_id'][i]), []).append(j)
    weights = np.empty(len(ix), dtype=float)
    for records in groups.values():
        for rows in records.values():
            weights[rows] = 1.0 / (len(groups) * len(records) * len(rows))
    assert np.isclose(weights.sum(), 1.0)
    return weights, sum(map(len, groups.values()))


def normalize(x, y, ix, weights):
    def moments(a):
        sample = a[ix].astype(np.float64)
        mean = np.average(sample, axis=0, weights=weights)
        std = np.sqrt(np.average((sample - mean)**2, axis=0, weights=weights))
        return mean.astype(np.float32), std.astype(np.float32)
    xm, xs = moments(x)
    ym, ys = moments(y)
    # Same physical units as the original integer-valued telemetry and temperature mask.
    minimum = np.array(([25]*3 + [50]*3 + [10]*3 + [0.25])*2, dtype=np.float32)
    xs = np.maximum(xs, minimum)
    ys = np.maximum(ys, np.array([0.01, 0.005], np.float32))
    return np.clip((x-xm)/xs, -8, 8), (y-ym)/ys, xm, xs, ym, ys


class LowRankLinear(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.down = nn.Linear(base.in_features, LOW_RANK, bias=False)
        self.up = nn.Linear(LOW_RANK, base.out_features, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.base(x) + (2.0 * self.up(self.down(x))).to(x.dtype)


class NumericQwen(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone.requires_grad_(False)
        for block in self.backbone.layers[-4:]:
            for name in ('q_proj', 'v_proj'):
                current = getattr(block.self_attn, name)
                setattr(block.self_attn, name, LowRankLinear(current))
        width = backbone.config.hidden_size
        self.encoder = nn.Sequential(nn.Linear(20, 96), nn.SiLU(), nn.Linear(96, 3*width))
        self.slot = nn.Parameter(torch.randn(1, 3, width) * 0.12)
        self.read_token = nn.Parameter(torch.randn(1, 1, width) * 0.025)
        self.readout = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 48), nn.SiLU(), nn.Linear(48, 2))

    def forward(self, x):
        slots = self.encoder(x).reshape(len(x), 3, -1).float() + self.slot
        slots = 0.025 * F.layer_norm(slots, (slots.size(-1),))
        inputs = torch.cat((slots, self.read_token.expand(len(x), -1, -1)), dim=1)
        states = self.backbone(inputs_embeds=inputs.to(self.backbone.dtype), use_cache=False).last_hidden_state
        return self.readout(states[:, -1].float())


class NumericMLP(nn.Sequential):
    def __init__(self):
        super().__init__(nn.Linear(20, 96), nn.SiLU(), nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, 2))


def train_model(name, x, y, train, valid, probabilities, device, out, norm):
    torch.manual_seed(SEED)
    np_rng = np.random.default_rng(SEED)
    use_qwen = name == 'qwen_numeric_lora'
    if use_qwen:
        from transformers import AutoModel
        base = AutoModel.from_pretrained(MODEL_ID, revision=REVISION, dtype=torch.float16,
                                         attn_implementation='sdpa')
        model = NumericQwen(base)
    else:
        model = NumericMLP()
    model.to(device).train()
    params = [v for v in model.parameters() if v.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=(0.0006 if use_qwen else 0.0015), weight_decay=0.005)
    scaler = torch.amp.GradScaler('cuda', enabled=use_qwen, init_scale=32.0)
    tx = torch.tensor(x, dtype=torch.float32, device=device)
    ty = torch.tensor(y, dtype=torch.float32, device=device)
    tick = time.monotonic()
    skipped = 0
    recent_loss = []
    for step in range(STEPS):
        rows = np_rng.choice(train, size=BATCH, p=probabilities)
        ids = torch.as_tensor(rows, device=device)
        warmup = min(1.0, (step+1)/12.0)
        decay = 0.2 + 0.8*(1.0+math.cos(math.pi*step/(STEPS-1)))/2.0
        optimizer.param_groups[0]['lr'] = (0.0006 if use_qwen else 0.0015)*warmup*decay
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.float16, enabled=use_qwen):
            pred = model(tx[ids])
            loss = F.smooth_l1_loss(pred.float(), ty[ids], beta=0.4)
        if not torch.isfinite(loss):
            raise FloatingPointError(f'{name} non-finite loss at {step}')
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        skipped += int(scaler.get_scale() < old_scale)
        recent_loss.append(float(loss.detach()))
        if (step+1) % 50 == 0:
            print(f'{name} {step+1}/{STEPS} training loss={np.mean(recent_loss):.4f} elapsed={time.monotonic()-tick:.0f}s', flush=True)
            recent_loss.clear()
    if skipped > STEPS//10:
        raise FloatingPointError(f'{name}: too many skipped optimizer steps ({skipped})')
    model.eval()
    estimates = []
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16, enabled=use_qwen):
        for j in range(0, len(valid), BATCH):
            idx = torch.as_tensor(valid[j:j+BATCH], device=device)
            estimates.append(model(tx[idx]).float().cpu().numpy())
    xm, xs, ym, ys = norm
    estimates = np.concatenate(estimates)*ys + ym
    if not np.isfinite(estimates).all():
        raise FloatingPointError(f'{name} produced non-finite validation estimates')
    state = {k: v.detach().cpu() for k, v in model.named_parameters() if v.requires_grad}
    filename = out / (name+'.pt')
    tmp = filename.with_suffix('.pt.tmp')
    torch.save({'trainable_weights': state, 'normalization': dict(x_mean=xm.tolist(), x_std=xs.tolist(),
               y_mean=ym.tolist(), y_std=ys.tolist()), 'revision': REVISION if use_qwen else None}, tmp)
    tmp.replace(filename)
    metadata = {'trainable_parameters': sum(v.numel() for v in params), 'steps': STEPS,
                'skipped_steps': skipped, 'elapsed_s': round(time.monotonic()-tick, 2)}
    del model, optimizer, params, tx, ty, state
    if use_qwen:
        del base
    torch.cuda.empty_cache()
    return estimates, metadata


def metrics(p, y, rows, predictions):
    err = (predictions-y[rows])*100.0
    groups = {}
    for cell in sorted(set(p['cell_id'][rows])):
        e = err[p['cell_id'][rows] == cell]
        groups[str(cell)] = {'count': len(e), 'mae': np.mean(abs(e), axis=0).tolist(),
                             'rmse': np.sqrt(np.mean(e**2, axis=0)).tolist(), 'bias': e.mean(axis=0).tolist()}
    low = y[rows, 0] < 0.25
    return {'n': len(rows), 'by_cell': groups, 'macro_mae': np.mean([a['mae'] for a in groups.values()], axis=0).tolist(),
            'macro_rmse': np.mean([a['rmse'] for a in groups.values()], axis=0).tolist(),
            'low_soc_n': int(low.sum()), 'low_soc_mae': float(np.mean(abs(err[low, 0]))) if low.any() else None}


def run():
    if not torch.cuda.is_available():
        raise RuntimeError('This experiment requires the existing Colab GPU runtime.')
    pilot = load_pilot()
    p, x, y, small, full, fixed, canonical, old_predictions, old_report = prepare(pilot)
    run_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    out = PARENT / ('soc_numeric_qwen_' + run_hash[:10])
    out.mkdir(exist_ok=True)
    idx = {i: j for j, i in enumerate(canonical)}
    fixed_ix = np.array([idx[i] for i in fixed])
    baseline = metrics(p, y, fixed, old_predictions)
    np.testing.assert_allclose(baseline['macro_mae'][0], old_report['metrics']['qwen_frozen_shared_head']['macro_cell']['soc']['mae_pp'], atol=1e-4, rtol=0)
    results = {'script_sha256': run_hash, 'pairs_sha256': old_report['pairs_sha256'], 'revision': REVISION,
               'seed': SEED, 'gpu': torch.cuda.get_device_name(), 'torch': str(torch.__version__),
               'train_cells': old_report['train_cells'], 'val_cells': old_report['validation_cells'],
               'fixed_validation': len(fixed), 'all_validation_discharges': len(canonical),
               'steps_per_neural_model': STEPS, 'batch': BATCH, 'fixed_original_text_qwen': baseline,
               'targets': ['SoC','SoH'], 'unit': 'percentage point', 'arms': {}}
    print(f'OUTPUT {out}\nSame {len(fixed)} validation records; {len(canonical)} distinct validation discharges on the same two cells.', flush=True)
    for label, train in [('original_64', small), ('all_training_windows', full)]:
        cell_out = out / label
        cell_out.mkdir(exist_ok=True)
        w, records = training_weights(p, train)
        zx, zy, xm, xs, ym, ys = normalize(x, y, train, w)
        arm = results['arms'][label] = {'train_windows': len(train), 'train_records': records, 'models': {}}
        print(f'{label}: {len(train)} training windows, {records} discharges, {len(fixed)} matched validation records', flush=True)
        for name in ('extra_trees', 'numeric_mlp', 'qwen_numeric_lora'):
            checkpoint = cell_out / (name+'_predictions.npz')
            info = cell_out / (name+'_training.json')
            if checkpoint.exists() and info.exists():
                meta = json.loads(info.read_text())
                assert meta['script_sha256'] == run_hash and meta['pairs_sha256'] == old_report['pairs_sha256']
                assert pilot.sha256(checkpoint) == meta['prediction_hash']
                with np.load(checkpoint, allow_pickle=False) as f:
                    assert np.array_equal(f['rows'], canonical)
                    yp = f['predictions']
            else:
                if name == 'extra_trees':
                    tree_weights = None if label == 'original_64' else w*len(w)
                    yp = np.column_stack([ExtraTreesRegressor(n_estimators=96, min_samples_leaf=2, n_jobs=2, random_state=SEED).fit(
                        x[train], y[train, j], sample_weight=tree_weights).predict(x[canonical]) for j in (0, 1)])
                    meta = {'estimators_per_target': 96}
                else:
                    yp, meta = train_model(name, zx, zy, train, canonical, w, 'cuda', cell_out, (xm, xs, ym, ys))
                tmp = checkpoint.with_suffix('.npz.tmp')
                with tmp.open('wb') as f:
                    np.savez(f, rows=canonical, predictions=yp)
                tmp.replace(checkpoint)
                meta.update(script_sha256=run_hash, pairs_sha256=old_report['pairs_sha256'], prediction_hash=pilot.sha256(checkpoint))
                save_json(info, meta)
            scores = {'training': meta, 'original32': metrics(p, y, fixed, yp[fixed_ix]),
                      'all_discharges': metrics(p, y, canonical, yp)}
            if label == 'original_64' and name == 'extra_trees':
                reference = old_report['metrics']['numeric_trees']['macro_cell']
                np.testing.assert_allclose(scores['original32']['macro_mae'], [reference[t]['mae_pp'] for t in ('soc','soh')], atol=1e-5, rtol=0)
            arm['models'][name] = scores
            fields = ['cell','record','soc_endpoint_s','original32','true_soc','true_soh','pred_soc','pred_soh']
            predictions_csv = cell_out / (name+'_predictions.csv')
            tmp = predictions_csv.with_suffix('.csv.tmp')
            fixed_set = set(fixed)
            with tmp.open('w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f); writer.writerow(fields)
                for i, row in zip(canonical, yp):
                    writer.writerow([p['cell_id'][i], p['record_id'][i], p['t_soc_s'][i], int(i in fixed_set), *y[i], *row])
            tmp.replace(predictions_csv)
            print(f"{label} {name} original32 MAE {np.round(scores['original32']['macro_mae'], 3).tolist()} | all discharges {np.round(scores['all_discharges']['macro_mae'], 3).tolist()}", flush=True)
            save_json(out/'report.json', results)
    results['status'] = 'complete'
    save_json(out/'report.json', results)
    with (out/'scores.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f); writer.writerow(['training','model','validation','n','soc_mae_pp','soh_mae_pp','soc_rmse_pp','soh_rmse_pp','low_soc_n','low_soc_mae_pp'])
        for label, arm in results['arms'].items():
            for name, score in arm['models'].items():
                for mode in ('original32','all_discharges'):
                    row = score[mode]
                    writer.writerow([label,name,mode,row['n'],*row['macro_mae'],*row['macro_rmse'],row['low_soc_n'],row['low_soc_mae']])
    print('COMPLETE', out/'scores.csv', flush=True)


if __name__ == '__main__':
    run()
