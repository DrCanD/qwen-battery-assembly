"""Replay the locked battery study using recorded board predictions and meter samples."""
from __future__ import annotations

import argparse
import io
import json
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
WORK = ROOT / "pi/work"
RESULTS = ROOT / "pi/outputs"


def read(filename):
    return pd.read_csv(RESULTS / filename)


def compare(reference, generated, keys, columns):
    left = reference.set_index(keys).sort_index()
    right = generated.set_index(keys).sort_index()
    pd.testing.assert_index_equal(left.index, right.index)
    np.testing.assert_allclose(left[columns], right[columns], rtol=1e-7,
                               atol=1e-8, equal_nan=True)


def verify_x86():
    """Recalculate each x86 estimator's cell-weighted errors from the saved predictions."""
    folder = ROOT / "x86_results/runtimes"
    cell_rows = []
    summary_rows = []
    for dataset, count in (("XJTU", 1473), ("KIT", 168)):
        native = pd.read_csv(folder / f"{dataset}_predictions.csv.gz").set_index("record", verify_integrity=True).sort_index()
        exported = pd.read_csv(folder / f"{dataset}_et_predictions.csv.gz").set_index("record", verify_integrity=True).sort_index()
        shared = ["cell", "y_soc", "y_soh", "draw_ah"]
        pd.testing.assert_frame_equal(native[shared], exported[shared])
        assert len(native) == count
        data = native.join(exported.drop(columns=shared), validate="one_to_one")
        for model in ("NASM", "llama_fixed", "llama_calibrated", "ET_fixed", "ET_calibrated", "telemetry_baseline"):
            error = pd.DataFrame({
                target: 100 * (data[f"{model}_{target}"] - data[f"y_{target}"]).abs()
                for target in ("soc", "soh")
            })
            per_cell = error.groupby(data["cell"]).mean()
            cell_rows.append(per_cell.reset_index().assign(dataset=dataset, model=model))
            summary_rows.append(dict(
                dataset=dataset, model=model, soc=per_cell.soc.mean(), soh=per_cell.soh.mean(),
                both_cells=per_cell.lt(1).all(axis=1).sum(), cells=len(per_cell), records=len(data),
                worst_soc=per_cell.soc.max(), worst_soh=per_cell.soh.max(),
            ))
    compare(pd.read_csv(folder / "all_cells.csv"), pd.concat(cell_rows),
            ["dataset", "model", "cell"], ["soc", "soh"])
    scores = pd.DataFrame(summary_rows)
    keys = ["dataset", "model"]
    compare(pd.read_csv(folder / "all_scores.csv"), scores, keys, scores.columns.drop(keys))
    print("x86-64: verified cell and dataset accuracy for six estimators on 1,641 records.")


def verify_pi():
    """Recompute eight accuracy and sixteen hardware rows using the run's aggregation."""
    import combined
    import shutil
    with tempfile.TemporaryDirectory() as folder:
        scratch = Path(folder)
        for name in ("02_regresyon", "03_executorch"):
            shutil.copytree(RESULTS / name, scratch / name)
        combined.OUT = scratch
        combined.combine()
        for table, keys in [
            ("Pi5_dogruluk_hucreleri.csv", ["dataset", "model", "cell"]),
            ("Pi5_dogruluk_ozeti.csv", ["dataset", "model"]),
            ("Pi5_donanim_ozeti.csv", ["dataset", "model", "threads"]),
        ]:
            expected = read(table)
            cols = [c for c in expected.select_dtypes("number").columns if c not in keys]
            compare(expected, pd.read_csv(scratch / table), keys, cols)
    print("Accuracy reproduced from 1,641 held-out records for all four estimates.")
    print("16 hardware configurations verified against timing and 12-rail energy traces.")


def verify_dynamic():
    import dynamic_metrics
    keys = ["record", "method", "start_shift_pp", "state", "section"]
    ref = read("01_dinamik_kayit_hatalari.csv")
    caps = read("01_dinamik_kapasite.csv")
    measured = []
    samples = 0
    delta_error = 0.0
    with zipfile.ZipFile(WORK / "dynamic_inputs.zip") as archive:
        for r in caps.itertuples():
            with np.load(io.BytesIO(archive.read(f"{r.index:02d}.npz"))) as data:
                t, draw, y = (data[k] for k in ("t", "q", "y"))
            samples += len(t)
            ranges = {"all": (0, t[-1]), "first10": (0, .1*t[-1]),
                      "last10": (.9*t[-1], t[-1]), "after300": (300, t[-1])}
            for method, capacity in [("Qwen", np.where(t>=300, r.qwen_capacity_ah, r.nominal)),
                                     ("Coulomb", r.nominal)]:
                states = [r.verified_initial + shift/100 - draw/capacity for shift in (0,-2)]
                delta_error = max(delta_error, abs((states[1]-states[0])*100+2).max())
                for shift, values in zip((0,-2),states):
                    for state, output in [("raw",values),("bounded",values.clip(0,1))]:
                        error = 100*(output-y)
                        valid = np.flatnonzero(np.isfinite(error))
                        for section, (lo,hi) in ranges.items():
                            scores=dynamic_metrics.metric(t,error,lo,hi)
                            measured.append(dict(record=r.record,method=method,start_shift_pp=shift,
                               state=state,section=section,**scores,end_error_pp=error[-1],
                               last_valid_error_pp=error[valid[-1]]))
    columns = ["mae","rmse","bias","coverage","end_error_pp","last_valid_error_pp"]
    compare(ref, pd.DataFrame(measured), keys, columns)
    assert len(caps)==43 and delta_error < 1e-10
    print(f"{len(caps)} dynamic records and {samples:,} samples verified; raw start difference = -2 pp.")


def verify_oxford():
    protocol=json.loads((RESULTS/"04_aktarim_protokolu.json").read_text())
    records=pd.read_csv(WORK/"oxford/records.csv").merge(
        read("04_pi_kapasite.csv"), on=["record","cell","split"], validate="one_to_one")
    support=records.set_index("record").loc[protocol["nested_support_record_order"]]
    tests=records[records.split.eq("test")]
    assert len(tests)==245 and len(support)==16 and set(tests.cell).isdisjoint(support.cell)
    rows=[]
    nominal=.740
    for r in tests.itertuples():
        with np.load(WORK / "oxford" / f"{r.index:03d}.npz") as data:
            t, q = data["t"], data["draw"]
        draw=np.r_[np.interp(300,t,q),q[t>300]]
        t=np.r_[300.,t[t>300]]
        ref=1-draw/r.measured_ah
        for b in protocol["target_capacity_budgets"]:
            s=support.iloc[:b]
            for method in ("qwen","regression"):
                field=method+"_ratio"
                offset=(s.measured_ah/nominal-s[field]).mean() if b else 0.
                ratio=getattr(r,field)+offset
                pred=np.clip(1-draw/(nominal*np.clip(ratio,.1,1.4)),0,1)
                mae=100*np.trapezoid(abs(pred-ref),t)/(t[-1]-t[0])
                rows.append(dict(budget=b,method=method,cell=r.cell,record=r.record,
                                 soc_mae_pp=mae,soh_ae_pp=100*abs(ratio-r.measured_ah/nominal)))
    scores=pd.DataFrame(rows)
    compare(read("04_aktarim_kayitlari.csv"),scores,["record","method","budget"],["soc_mae_pp","soh_ae_pp"])
    cell=scores.groupby(["cell","method","budget"],as_index=False)[["soc_mae_pp","soh_ae_pp"]].mean()
    cell=cell.rename(columns={"soh_ae_pp":"soh_mae_pp"})
    compare(read("04_aktarim_hucreleri.csv"), cell, ["cell", "method", "budget"], ["soc_mae_pp", "soh_mae_pp"])
    group=cell.groupby(["budget","method"],as_index=False)[["soc_mae_pp","soh_mae_pp"]].mean()
    compare(read("04_aktarim_ozeti.csv"),group,["budget","method"],["soc_mae_pp","soh_mae_pp"])
    print("Oxford: 16 support records, 245 test records, 2,450 paired record/method/budget rows verified.")


def verify_regression():
    from reg_engine import Regression
    from threadpoolctl import threadpool_limits
    for ds in ("KIT","XJTU"):
        folder=WORK/"regression"
        model=Regression(folder,ds)
        with np.load(folder/(ds+"_data.npz")) as data:
            r=read("02_regresyon/"+ds+"_predictions.csv")
            assert list(data["test_ids"])==list(r.record)
            with threadpool_limits(limits=1):
                predictions=np.array([model.infer(row.tobytes()) for row in data["test"]])
        error=np.max(abs(predictions-r[["pi_soc","pi_soh"]].values),axis=0)*100
        assert error.max()<=0.01, error
        print(f"{ds} regression re-executed on {len(r)} records; maximum differences (pp) {error}.")


if str(WORK) not in sys.path:
    sys.path.insert(0,str(WORK))

def main():
    checks = {"x86": verify_x86, "pi": verify_pi, "dynamic": verify_dynamic,
              "regression": verify_regression, "oxford": verify_oxford}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checks", nargs="*", metavar="CHECK",
                        help="One or more of: " + ", ".join(checks) + ". The default runs all checks.")
    args = parser.parse_args()
    for name in args.checks:
        if name not in checks:
            parser.error(f"Unknown check {name!r}. Choose from {', '.join(checks)}.")
    for name in args.checks or checks:
        checks[name]()


if __name__ == "__main__":
    main()
