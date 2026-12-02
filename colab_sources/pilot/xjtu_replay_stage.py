"""Rebuild causal endpoint pairs for XJTU development cells from frozen source.

Colab CLI: python -u xjtu_replay_stage.py --out /content/xjtu_replay --per-batch 1
Function: run(archive_root, out, per_batch=1, raw_root=None, max_cells=None).
Output: aligned_dev.npz and replay_report.json. Per-cell files allow safe resumption.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import zipfile

import numpy as np


DEFAULT_ROOT = "/content/drive/MyDrive/Research/AKIDA_All_Datasets_20261026"
RAW = "/content/drive/MyDrive/MAGNET_Study/Data/XJTU battery dataset"
SCHEMA = 1


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def save_json(path, data):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False, encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        tmp = stream.name
    os.replace(tmp, path)


def save_npz(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        np.savez_compressed(stream, **data)
        tmp = stream.name
    os.replace(tmp, path)


def checked(ok, message):
    if not ok:
        raise ValueError(message)


def load_frozen(root, task):
    folder = root / "final_evaluation_v1" / "bundles" / ("XJTU_" + task)
    m = json.loads((folder / "manifest.json").read_text())
    expected = m["files_sha256"]["dev.npz"]
    checked(sha(folder / "dev.npz") == expected, "Development bundle checksum differs: " + task)
    with np.load(folder / "dev.npz", allow_pickle=False) as f:
        arrays = {k: f[k] for k in ("X", "y", "record_id", "cell_id")}
    return m, arrays


def indices(data, cell):
    return np.flatnonzero(data["cell_id"] == cell)


def check_one(ref, pos, record, x, y, stats):
    checked(ref["record_id"][pos] == record, "Frozen record order differs: " + record)
    old = ref["X"][pos]
    label_delta = float(abs(ref["y"][pos] - y))
    feature_delta = float(np.max(np.abs(old.astype(np.float64) - x)))
    stats["max_abs_target_replay"] = max(label_delta, stats["max_abs_target_replay"])
    stats["max_abs_feature_replay"] = max(feature_delta, stats["max_abs_feature_replay"])
    stats["features_bit_equal_rows"] += int(np.array_equal(old, x))
    stats["targets_bit_equal_rows"] += int(label_delta == 0)
    checked(np.array_equal(old[:73], x[:73]), f"Frozen measured telemetry or mask differs at {pos} {record}")
    checked(feature_delta <= 2e-6 and label_delta <= 1e-12,
            f"Frozen row {pos} {record}: max feature diff {feature_delta:g}, target diff {label_delta:g}")


def replay_cell(source, expected, lock, metas, dev, cache, modules):
    bundles, features, prepare, qualify = modules
    cell = source["cell_id"]
    result = prepare._cache_cell("XJTU", source, cache, lock)
    checked(result["source_sha256"] == expected, "Raw checksum differs: " + cell)
    factory = lambda: qualify.iter_record_cache(cache)
    tasks = ("soh", "soc")
    specs = [bundles._spec(r, k, tasks) for k, r in enumerate(factory())]
    soc_cap = metas["soc"]["caps"]["soc_windows_per_cell"]
    soh_cap = metas["soh"]["caps"]["soh_records_per_cell"]
    selected_soc = bundles.select_records([r for r in specs if r["soc"]], soc_cap)
    quota = bundles._slots({r["record_id"]: 128 for r in selected_soc}, soc_cap)
    selected_soh = {r["record_id"] for r in bundles.select_records([r for r in specs if r["soh"]], soh_cap)}
    soc_idx, soh_idx = (indices(dev[t], cell) for t in ("soc", "soh"))
    checked(len(soc_idx) > 0 and len(soh_idx) > 0, "Empty reference split for " + cell)
    soc_count = soh_count = early = missing = 0
    stats = {t: {"max_abs_target_replay": 0., "max_abs_feature_replay": 0.,
                 "features_bit_equal_rows": 0, "targets_bit_equal_rows": 0} for t in ("soh", "soc")}
    paired_soc, paired_soh, endpoint, available, last_soc_obs, last_soh_obs = [], [], [], [], [], []
    for k, record in enumerate(factory()):
        item = bundles._spec(record, k, tasks)
        rid = item["record_id"]
        checked(item == specs[k], "Source record order changed")
        hpos = hstamp = hlast = None
        if rid in selected_soh:
            try:
                hx, ha = features.soh_features(record)
            except features.IneligibleWindow:
                pass
            else:
                hpos = soh_idx[soh_count]
                check_one(dev["soh"], hpos, rid, hx, item["target"], stats["soh"])
                hstamp, hlast = ha["window_end_s"], ha["last_input_time_s"]
                checked(hlast <= hstamp, "Noncausal SoH features")
                soh_count += 1
        if rid not in quota:
            continue
        phase = int.from_bytes(hashlib.sha256(f"{bundles.SEED}:{rid}".encode()).digest()[:8], "big") / 2**64
        try:
            for x, y, audit in features.soc_windows(record, max_windows=quota[rid], selection_phase=phase):
                spos = soc_idx[soc_count]
                check_one(dev["soc"], spos, rid, x, y, stats["soc"])
                soc_count += 1
                t = audit["window_end_s"]
                checked(audit["last_input_time_s"] <= t, "Noncausal SoC features")
                if hpos is None:
                    missing += 1
                elif t < hstamp:
                    early += 1
                else:
                    paired_soc.append(spos)
                    paired_soh.append(hpos)
                    endpoint.append(t)
                    available.append(hstamp)
                    last_soc_obs.append(audit["last_input_time_s"])
                    last_soh_obs.append(hlast)
        except features.IneligibleWindow:
            pass  # Frozen writer skips a record that fails its window gate.
    checked(soc_count == len(soc_idx) and soh_count == len(soh_idx),
            f"Incomplete replay {cell} SoC {soc_count}/{len(soc_idx)}, SoH {soh_count}/{len(soh_idx)}")
    si, hi = np.asarray(paired_soc, dtype=np.int64), np.asarray(paired_soh, dtype=np.int64)
    checked(len(si) and len(si) + early + missing == soc_count, "Pair count inconsistency")
    result_data = {"X_soc": dev["soc"]["X"][si], "X_soh": dev["soh"]["X"][hi],
                   "y_soc": dev["soc"]["y"][si], "y_soh": dev["soh"]["y"][hi],
                   "cell_id": dev["soc"]["cell_id"][si], "record_id": dev["soc"]["record_id"][si],
                   "t_soc_s": np.asarray(endpoint), "t_soh_available_s": np.asarray(available),
                   "last_soc_input_s": np.asarray(last_soc_obs), "last_soh_input_s": np.asarray(last_soh_obs),
                   "dev_soc_row": si, "dev_soh_row": hi}
    details = {"cell": cell, "soc_replayed": soc_count, "soh_replayed": soh_count, "equivalence": stats,
               "paired_causal": len(si), "paired_unique_records": len(set(result_data["record_id"])),
               "missing_soh": missing, "before_soh_available": early}
    return result_data, details


def run(archive_root, out, per_batch=1, raw_root=None, max_cells=None):
    root, out = Path(archive_root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    checked(per_batch >= 0 and (max_cells is None or max_cells > 0), "Invalid cell selection")
    metas, dev = {}, {}
    for t in ("soh", "soc"):
        metas[t], dev[t] = load_frozen(root, t)
    m = metas["soc"]
    group = m["counts"]
    lock = m["source_metadata"]["source_code_sha256"]
    checked(lock == metas["soh"]["source_metadata"]["source_code_sha256"], "Source versions differ")
    checked(group["development_cells"] == metas["soh"]["counts"]["development_cells"], "Development identities differ")
    checked(not set(group["development_cells"]) & set(group["heldout_cells"]), "Leaked split identity")
    checked(set(group["development_cells"]) == set(dev["soc"]["cell_id"]) == set(dev["soh"]["cell_id"]),
            "Unexpected development bundle membership")
    code_zip = root / "new_sources_batch1_v3.zip"
    records = {row["cell_id"]: row["source_sha256"] for row in m["source_metadata"]["source_qualification"]}
    with tempfile.TemporaryDirectory(prefix="xjtu_frozen_") as work:
        work = Path(work)
        with zipfile.ZipFile(code_zip) as files:
            for name in ["prepare_remote.py","bundles.py","features.py","qualify_records.py",
                         "adapters/xjtu.py","adapters/evtol.py","adapters/nasa_rw.py","remote_source_plan.json"]:
                files.extract(name, work)
        for filename, digest in lock.items():
            observed = "adapters/xjtu.py" if filename == "adapter.py" else filename
            checked(sha(work / observed) == digest, "Frozen source hash differs: " + observed)
        checked(sha(work / "remote_source_plan.json") == m["source_metadata"]["source_split_plan_sha256"],
                "Frozen raw-source plan checksum differs")
        sys.path.insert(0, str(work))
        import bundles, features, prepare_remote, qualify_records
        modules = bundles, features, prepare_remote, qualify_records
        for mod in [*modules, prepare_remote.xjtu]:
            checked(Path(mod.__file__).resolve().is_relative_to(work.resolve()), "Another version already imported; run in fresh process")
        plan = json.loads((work / "remote_source_plan.json").read_text())["families"]["XJTU"]
        checked(set(plan["holdout_cells"]) == set(group["heldout_cells"]), "Source split mismatch")
        all_dev = [dict(v) for v in plan["files"] if v["cell_id"] in group["development_cells"]]
        selected = []
        for batch in sorted(set(v["batch"] for v in all_dev)):
            subset = [v for v in all_dev if v["batch"] == batch]
            selected.extend(subset[:per_batch] if per_batch else subset)
        if max_cells:
            selected = selected[:max_cells]
        checked(bool(selected), "No selected cells")
        cell_root = out / "cells"
        cell_root.mkdir(exist_ok=True)
        job = {"schema": SCHEMA, "dev_hashes": {t:metas[t]["files_sha256"]["dev.npz"] for t in metas},
               "code_zip_sha256": sha(code_zip), "stage_sha256": sha(__file__)}
        catalog = [{"cell":s["cell_id"],"batch":s["batch"],"bytes":s["bytes"]} for s in selected]
        report = {**job, "feature_contract":"73 telemetry/mask fields exact; remaining 5 summaries absolute tolerance 2e-6, labels 1e-12. All output features and labels taken verbatim from frozen dev.npz.", "status":"RUNNING", "selection":catalog, "test_npz_opened":False, "cells":[]}
        save_json(out / "replay_report.json", report)
        try:
            for src in selected:
                cell = src["cell_id"]
                archive = cell_root / (cell + ".npz")
                receipt = cell_root / (cell + ".json")
                identity = {**job, "raw_sha256": records[cell], "cell_id": cell}
                if archive.exists() and receipt.exists():
                    prior = json.loads(receipt.read_text())
                    if prior["identity"] == identity and sha(archive) == prior["npz_sha256"]:
                        report["cells"].append(prior["counts"])
                        save_json(out/"replay_report.json",report)
                        print("REPLAY_RESUMED",cell,flush=True)
                        continue
                if raw_root:
                    rel = Path(src["path"]).relative_to(RAW)
                    src["path"] = str(Path(raw_root) / rel)
                print("REPLAY_START", cell, src["path"], flush=True)
                with tempfile.TemporaryDirectory(prefix="xjtu_cell_") as tmp:
                    arrays, counts = replay_cell(src, records[cell], lock, metas, dev, Path(tmp)/"cache", modules)
                save_npz(archive, arrays)
                save_json(receipt, {"identity": identity, "npz_sha256": sha(archive), "counts":counts})
                report["cells"].append(counts)
                save_json(out / "replay_report.json", report)
                print("REPLAY_CELL_PASS", json.dumps(counts), flush=True)
            parts = []
            for src in selected:
                with np.load(cell_root / (src["cell_id"]+".npz"), allow_pickle=False) as data:
                    parts.append({k:data[k] for k in data.files})
            out_data = {k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
            checked((out_data["t_soc_s"] >= out_data["t_soh_available_s"]).all(), "Future-prefix inclusion")
            save_npz(out / "aligned_dev.npz", out_data)
            report.update(status="PASS", paired_windows=len(out_data["y_soc"]),
                          paired_records=len(set(zip(out_data["cell_id"],out_data["record_id"]))),
                          aligned_sha256=sha(out / "aligned_dev.npz"))
            save_json(out / "replay_report.json", report)
            print("REPLAY_PASS",report["paired_windows"],report["paired_records"],flush=True)
            return report
        except Exception as exc:
            report.update(status="FAILED",error=f"{type(exc).__name__}: {exc}")
            save_json(out / "replay_report.json", report)
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", default=DEFAULT_ROOT)
    parser.add_argument("--out", required=True)
    parser.add_argument("--raw-root", default=None)
    parser.add_argument("--per-batch", type=int, default=1, help="first N frozen development identities per batch; 0 = all development")
    parser.add_argument("--max-cells", type=int, default=None)
    args = parser.parse_args()
    run(args.archive_root,args.out,args.per_batch,args.raw_root,args.max_cells)
