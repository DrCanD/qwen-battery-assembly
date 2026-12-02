"""Measured drive-cycle V/I/T and explicitly qualified SoC references only.

TU Berlin: use 1_split source SOC unchanged. The author documents full-charge
starts and coulomb counting; no normalization to the observed file's final SOC.
HG2/P45B: a capacity/current trace alone does not establish initial SOC. These
readers require an explicit externally verified label contract before producing
eligible labels. ECM simulated states are never accepted as measured targets.
"""
from __future__ import annotations

from pathlib import Path
import re
import numpy as np

TU_CELLS = {1: "NMC063", 2: "NMC063", 3: "NMC063", 8: "NMC063",
            4: "NMC068", 5: "NMC068", 6: "NMC068", 7: "NMC068",
            9: "NMC069", 10: "NMC069", 11: "NMC069", 12: "NMC069"}
TU_NOMINAL_AH = 4.93
HG2_NOMINAL_AH = 3.0
P45B_NOMINAL_AH = 4.5
SOURCE_LABEL_AUDIT = {
    "TU_Berlin": {
        "readme": "https://drive.google.com/file/d/1S4ykqZdaGnLO-ch3Cdwcu1rU-qajRXHn/view",
        "dataset": "https://doi.org/10.14279/depositonce-21133",
        "paper": "https://doi.org/10.1016/j.est.2024.114888",
        "physical_cells": 3, "nominal_capacity_ah": 4.93,
        "source_soc": "Author-supplied fractional coulomb-count reference; each split starts full and ends at2.5V",
        "denominator": "Numerical reference capacity not specified in README. Preserve author labels; audit implied value only.",
        "preferred_source": "1_split; 2_preprocessed is linearly interpolated and not strict causal telemetry",
        "previous_test_exposure": "All temperatures and old profile test7,8,12 were used in prior local SoC studies",
    },
    "McMaster_HG2": {
        "dataset": "https://data.mendeley.com/datasets/b5mj79w5w9/2",
        "physical_cells": 1, "nominal_capacity_ah": 3.0,
        "source_soc": "Ah is a measured charge counter, not an independently specified SoC label",
        "pending": "Initial charge-state/counter anchor and reference-capacity convention per original test must be supplied",
        "previous_exposure": "Local cache contains prior train/validation -10,0,10,25C; not independent unseen cells",
    },
    "Molicel_P45B": {
        "dataset": "https://zenodo.org/records/19052626",
        "readme": "https://zenodo.org/records/19052626/files/readme_Molicel_P45B_dataset_AE.txt?download=1",
        "nominal_capacity_ah": 4.5, "physical_cells": None,
        "source_soc": "Cycling measurements and ECM simulations coexist. Simulated states are not measured reference targets.",
        "pending": "Experimental CSV headers, physical identity and externally documented charge-state/calibration anchor",
    },
}


def _vector(value):
    return np.asarray(value, dtype=np.float64).reshape(-1)


def _read_csv(path, columns):
    import pandas as pd
    data = pd.read_csv(path, usecols=list(columns))
    return {k: data[k].to_numpy(dtype=np.float64) for k in columns}


def _time_qc(t):
    if len(t) < 2 or not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0):
        raise ValueError("Measured time must be finite, strictly increasing and length>=2; no silent sort/dedup")


def _base(family, path, cell_id, condition, t, v, current_discharge, temp, nominal):
    t, v, i, temp = map(_vector, (t, v, current_discharge, temp))
    if len({len(x) for x in (t, v, i, temp)}) != 1:
        raise ValueError("Unequal drive-cycle channel lengths")
    _time_qc(t)
    return {
        "family": family, "cell_id": cell_id, "record_id": f"{cell_id}/{Path(path).stem}",
        "condition": condition, "t_s": t - t[0], "voltage_v": v,
        "current_a": i, "temperature_c": temp, "nominal_capacity_ah": nominal,
        "metadata": {"source_path": str(path), "source_time_start_s": float(t[0]),
                     "feature_origin_s": 0., "task": "SoC", "step_kind": "drive_cycle",
                     "source_time_unit": "seconds", "reference_candidate": None},
    }


def _integral_charge_audit(t, charge_current, y):
    """Label-only audit, never used to create, re-scale or select target values."""
    dq = np.diff(t) * (charge_current[:-1] + charge_current[1:]) * .5 / 3600.
    q = np.r_[0., np.cumsum(dq)]
    dy = y - y[0]
    mask = np.isfinite(q) & np.isfinite(dy) & (np.abs(dy) > .02)
    ratios = q[mask] / dy[mask]
    ratios = ratios[np.isfinite(ratios)]
    return {"implied_reference_capacity_ah_p05_p50_p95": np.quantile(ratios, [.05, .5, .95]).tolist() if len(ratios) else None,
            "net_integrated_charge_ah": float(q[-1]) if np.isfinite(q[-1]) else None,
            "source_soc_first_last": [float(y[0]), float(y[-1])],
            "audit_used_as_model_input_or_label_adjustment": False}


def tu_record_from_arrays(data, path, *, allow_resampled=False):
    name = Path(path).name
    match = re.fullmatch(r"(\d+)_(.+)_(5|15|25|35|45)deg(_raw)?\.csv", name)
    if not match or int(match.group(1)) not in TU_CELLS:
        raise ValueError("Unverified TU Berlin drive-profile filename")
    if match.group(4) != "_raw" and not allow_resampled:
        raise ValueError("Use original1_split *_raw.csv; author-resampled files require explicit noncausal-source opt-in")
    number, profile, temperature = int(match.group(1)), match.group(2), int(match.group(3))
    t, v, i, temp, y = (_vector(data[k]) for k in ("Time", "Voltage", "Current", "Temperature", "SOC"))
    if len(y) != len(t) or not np.all(np.isfinite(y)) or y.min() < -1e-6 or y.max() > 1.000001:
        raise ValueError("Source SOC must be a finite fraction; no implicit percent conversion or clipping")
    if abs(y[0] - 1.) > 1e-6:
        raise ValueError("Author's full-start split contract does not match source record")
    cell = TU_CELLS[number]
    r = _base("TU_Berlin", path, cell, f"{profile}/{temperature}C", t, v, -i, temp, TU_NOMINAL_AH)
    r["metadata"].update({
        "source_profile": profile, "source_profile_number_audit_only": number,
        "ambient_temperature_c": temperature, "physical_identity_source": SOURCE_LABEL_AUDIT["TU_Berlin"]["readme"],
        "split_unit": "cell", "cross_cell_eligible": True, "physical_cell_count": 3,
        "temperature_provenance": "measured cell surface temperature", "source_current_sign": "positive charge",
        "source_resampled": match.group(4) != "_raw",
        "source_label_audit": _integral_charge_audit(t, i, y),
        "soc_reference": {
            "usable": True, "primary_ranking_eligible": True, "values": y,
            "kind": "author_supplied_coulomb_count_reference", "independent_soc_instrumentation": False,
            "initial_soc": 1., "initial_state_evidence": "Author README:1C CC4.2V/CV.02C cutoff+2h rest before each split",
            "capacity_denominator_ah": None,
            "capacity_denominator_note": SOURCE_LABEL_AUDIT["TU_Berlin"]["denominator"],
            "label_transformation": "none", "reference_source": SOURCE_LABEL_AUDIT["TU_Berlin"]["dataset"],
        },
    })
    return r


def iter_tu_records(path, *, allow_resampled=False):
    data = _read_csv(path, ("Time", "Voltage", "Current", "Temperature", "SOC"))
    yield tu_record_from_arrays(data, path, allow_resampled=allow_resampled)


def _external_reference(t, charge_current, reference, *, counter_ah=None):
    """Explicit reference contract; never estimate capacity from file extrema.

    Required: initial_soc, capacity_ah, initial_state_evidence, capacity_evidence,
    capacity_available_before_record=True, reference_kind. Counter mode also
    requires counter_at_anchor_ah. Integral mode requires anchor_time_s=t[0].
    Reference kind must be measured_capacity_coulomb_count or
    nominal_capacity_operational_coulomb_count; neither is an independent sensor.
    """
    if reference is None:
        return {"usable": False, "primary_ranking_eligible": False,
                "reason": "Initial charge-state and capacity reference are unverified; no synthetic label created"}
    allowed = {"measured_capacity_coulomb_count", "nominal_capacity_operational_coulomb_count"}
    if reference.get("reference_kind") not in allowed:
        raise ValueError("Only explicit measured/nominal coulomb-count reference is supported; model/ECM SOC is rejected")
    for key in ("initial_state_evidence", "capacity_evidence"):
        if not isinstance(reference.get(key), str) or not reference[key].strip():
            raise ValueError(f"Missing documented {key}")
    if reference.get("capacity_available_before_record") is not True:
        raise ValueError("Capacity denominator must be externally fixed before this record, never its partial Ah span")
    q, initial = float(reference["capacity_ah"]), float(reference["initial_soc"])
    if not np.isfinite(q) or q <= 0 or not np.isfinite(initial) or not 0 <= initial <= 1:
        raise ValueError("Invalid externally documented reference constants")
    if counter_ah is not None:
        counter = _vector(counter_ah)
        anchor = float(reference["counter_at_anchor_ah"])
        if len(counter) != len(t) or not np.all(np.isfinite(counter)) or not np.isfinite(anchor):
            raise ValueError("Invalid measured Ah counter or anchor")
        delta = counter - anchor
    else:
        if float(reference["anchor_time_s"]) != float(t[0]):
            raise ValueError("Current integral requires known SOC at the actual first measured timestamp")
        if not np.all(np.isfinite(charge_current)):
            raise ValueError("Cannot integrate missing current")
        delta = np.r_[0., np.cumsum(np.diff(t) * (charge_current[:-1] + charge_current[1:]) * .5 / 3600.)]
    y = initial + delta / q
    # Retain out-of-domain values for audit; downstream window selection reports them.
    return {"usable": True, "primary_ranking_eligible": True, "values": y,
            "kind": reference["reference_kind"], "capacity_denominator_ah": q,
            "initial_soc": initial, "independent_soc_instrumentation": False,
            "reference_contract": dict(reference), "out_of_domain_samples": int(np.sum((y < 0) | (y > 1))),
            "label_definition": "initialSOC+(measured charge since documented anchor)/external capacity",
            "label_clipped_or_span_normalized": False}


def hg2_record_from_arrays(data, path, *, reference=None, condition=None):
    t, v, i, temp, ah = (_vector(data[k]) for k in ("Time", "Voltage", "Current", "Battery_Temp_degC", "Ah"))
    r = _base("McMaster_HG2", path, "HG2_single_tested_cell", condition or "unresolved_profile_and_ambient", t, v, -i, temp, HG2_NOMINAL_AH)
    ref = _external_reference(t, i, reference, counter_ah=ah)
    dq = np.diff(t) * (i[:-1] + i[1:]) * .5 / 3600.
    integral = np.r_[0., np.cumsum(dq)]
    difference = (ah - ah[0]) - integral
    r["metadata"].update({
        "split_unit": "group", "cross_cell_eligible": False, "physical_cell_count": 1,
        "evaluation_tier": "single_cell_condition_transfer", "source_current_sign": "positive charge",
        "source": SOURCE_LABEL_AUDIT["McMaster_HG2"]["dataset"], "soc_reference": ref,
        "counter_current_integral_audit": {"max_abs_difference_ah": float(np.nanmax(np.abs(difference))),
                                           "counter_first_last_ah": [float(ah[0]), float(ah[-1])]},
        "identity_warning": "50 UUID files are recordings of one physical cell, not50 independent cells",
    })
    return r


def iter_hg2_records(path, *, reference=None, condition=None):
    from scipy.io import loadmat
    mat = loadmat(path, simplify_cells=True)
    candidates = [v for k, v in mat.items() if not k.startswith("__") and isinstance(v, dict)
                  and {"Time", "Voltage", "Current", "Battery_Temp_degC", "Ah"}.issubset(v)]
    if len(candidates) != 1:
        raise ValueError("Expected exactly one measured HG2 struct with verified V/I/T/time/Ah columns")
    yield hg2_record_from_arrays(candidates[0], path, reference=reference, condition=condition)


def p45b_record_from_arrays(data, path, *, reference=None, cell_id=None, condition=None):
    # These four names are experimental channels; never fall back to *_sim.
    t, v, i, temp = (_vector(data[k]) for k in ("t_s", "V_exp_V", "I_exp_A", "T_exp_degC"))
    r = _base("Molicel_P45B", path, cell_id or "P45B_identity_unresolved", condition or Path(path).stem, t, v, -i, temp, P45B_NOMINAL_AH)
    ref = _external_reference(t, i, reference)
    r["metadata"].update({
        "split_unit": "group", "cross_cell_eligible": False, "physical_cell_count": None,
        "evaluation_tier": "physical_identity_unresolved_condition_transfer",
        "source_current_sign": "positive charge", "source": SOURCE_LABEL_AUDIT["Molicel_P45B"]["dataset"],
        "soc_reference": ref, "simulated_columns_excluded": True,
        "physical_identity_verified": cell_id is not None,
        "label_warning": "ECM parameter tables, SOC_sim and model validation errors are not measured SoC labels",
    })
    return r


def iter_p45b_records(path, *, reference=None, cell_id=None, condition=None):
    data = _read_csv(path, ("t_s", "V_exp_V", "I_exp_A", "T_exp_degC"))
    yield p45b_record_from_arrays(data, path, reference=reference, cell_id=cell_id, condition=condition)
