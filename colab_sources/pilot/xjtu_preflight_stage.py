"""Verify the two frozen XJTU development bundles and map SoC rows to SoH records."""

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from zipfile import ZipFile

import numpy as np


RESEARCH = Path("/content/drive/MyDrive/Research")
DATASET = RESEARCH / "AKIDA_All_Datasets_20261026"
DEFAULT_BUNDLES = DATASET / "final_evaluation_v1/bundles"
DEFAULT_ARCHIVE = DATASET / "new_sources_batch1_v3.zip"
DEFAULT_OUT = RESEARCH / "Qwen_Batarya_SoC_SoH/runs/XJTU_pilot_v1"
MANIFEST_HASH = {
    "soc": "8250ee9205057b51c2e1c9595c7ebb64789817868b69805473c64e0943260ec4",
    "soh": "e6858644fdc264bb0dd5cd0f203c22e95efaae5ac915ca051e1e262c021066d8",
}


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_bundle(root, task):
    folder = root / ("XJTU_" + task)
    path = folder / "manifest.json"
    require(digest(path) == MANIFEST_HASH[task], f"Unexpected {task} manifest: {path}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    hashes = {}
    for filename in ("dev.npz", "feature_contract.json"):
        hashes[filename] = digest(folder / filename)
        require(hashes[filename] == manifest["files_sha256"][filename], f"Hash mismatch: {folder / filename}")
    contract = json.loads((folder / "feature_contract.json").read_text(encoding="utf-8"))
    with np.load(folder / "dev.npz", allow_pickle=False) as data:
        ids = {key: data[key] for key in ("cell_id", "record_id", "condition")}
    counts = manifest["counts"]
    require(all(arr.shape == (counts["development_rows"],) for arr in ids.values()), f"{task} key shapes")
    cells = set(ids["cell_id"])
    require(cells == set(counts["development_cells"]), f"{task} dev cell inventory mismatch")
    require(cells.isdisjoint(counts["heldout_cells"]), f"{task} split overlap")
    return manifest, contract, hashes, ids


def run_preflight(bundle_root=DEFAULT_BUNDLES, archive=DEFAULT_ARCHIVE, out=DEFAULT_OUT):
    """Write preflight/dev_record_join.npz and preflight/summary.json; return the summary."""
    root, archive, out = map(Path, (bundle_root, archive, out))
    info, contracts, hashes, ids = {}, {}, {}, {}
    for task in ("soc", "soh"):
        print(f"Checking XJTU_{task}: frozen files and development keys", flush=True)
        info[task], contracts[task], hashes[task], ids[task] = read_bundle(root, task)
    require(contracts["soc"] == contracts["soh"], "SoC and SoH feature contracts differ")
    for key in ("development_cells", "heldout_cells"):
        require(set(info["soc"]["counts"][key]) == set(info["soh"]["counts"][key]), f"Task split mismatch: {key}")
    print("Checking original preparation code in the source archive", flush=True)
    expected_code = info["soc"]["source_metadata"]["source_code_sha256"]
    require(expected_code == info["soh"]["source_metadata"]["source_code_sha256"], "Source versions differ across tasks")
    code_hashes = {}
    with ZipFile(archive) as package:
        for name, expected in expected_code.items():
            member = "adapters/xjtu.py" if name == "adapter.py" else name
            code_hashes[member] = hashlib.sha256(package.read(member)).hexdigest()
            require(code_hashes[member] == expected, f"Unexpected archived source: {member}")
    print("Joining development keys by physical cell and discharge record", flush=True)
    soc, soh = ids["soc"], ids["soh"]
    soh_keys = list(zip(soh["cell_id"], soh["record_id"]))
    lookup = {key: i for i, key in enumerate(soh_keys)}
    require(len(lookup) == len(soh_keys), "Ambiguous SoH rows for the same cell and record")
    soc_keys = zip(soc["cell_id"], soc["record_id"])
    mapping = np.fromiter((lookup.get(key, -1) for key in soc_keys), dtype=np.int32, count=len(soc["cell_id"]))
    paired = mapping >= 0
    match_rows = mapping[paired]
    require(len(np.unique(match_rows)) == len(soh_keys), "Some frozen SoH records have no development SoC window")
    require(np.array_equal(soc["condition"][paired], soh["condition"][match_rows]), "Cross-procedure join detected")
    cell_summary = []
    for cell in sorted(set(soc["cell_id"])):
        cell_rows = soc["cell_id"] == cell
        cell_summary.append({
            "cell_id": str(cell),
            "soc_windows": int(np.count_nonzero(cell_rows)),
            "soc_records": len(np.unique(soc["record_id"][cell_rows])),
            "paired_soc_windows": int(np.count_nonzero(paired & cell_rows)),
            "paired_soh_records": int(np.count_nonzero(soh["cell_id"] == cell)),
        })
    window_count = len(mapping)
    pair_count = int(paired.sum())
    summary = {
        "stage": "development_record_join_before_endpoint_recovery",
        "soc_windows": window_count,
        "soc_records": sum(c["soc_records"] for c in cell_summary),
        "soh_records": len(lookup),
        "paired_soc_windows": pair_count,
        "unpaired_soc_windows": window_count - pair_count,
        "development_cell_count": len(cell_summary),
        "historical_test_cell_count_from_manifests": len(info["soc"]["counts"]["heldout_cells"]),
        "test_npz_opened": False,
        "time_eligibility_checked": False,
        "manifest_sha256": MANIFEST_HASH,
        "verified_bundle_sha256": hashes,
        "verified_archived_code_sha256": code_hashes,
        "source_archive_sha256": digest(archive),
        "cell_summary": cell_summary,
        "map_definition": "soc_to_soh[i] is the zero-based SoH development row for SoC development row i, or -1. Shared record membership alone does not establish observation-time eligibility.",
    }
    directory = out / "preflight"
    directory.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(prefix=".writing_", dir=directory) as tmp:
        temp = Path(tmp)
        np.savez_compressed(temp / "dev_record_join.npz", soc_to_soh=mapping)
        summary["join_file_sha256"] = digest(temp / "dev_record_join.npz")
        with (temp / "summary.json").open("w", encoding="utf-8") as stream:
            json.dump(summary, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
        for name in ("dev_record_join.npz", "summary.json"):
            os.replace(temp / name, directory / name)
    print(f"Development record join verified: {pair_count:,}/{window_count:,} windows, {len(lookup):,} SoH records. Results: {directory}", flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundles", type=Path, default=DEFAULT_BUNDLES)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    run_preflight(args.bundles, args.archive, args.out)
