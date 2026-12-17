"""Summary of dose-plan-on-model-v1 across patients, paired with the doctor's plan of dose-pilot-v1.

For every patient with an accepted plan in BOTH runs (target D2/D98 below 1.25) it reports, on the
doctor's prostate: the share of its volume at 57 Gy or more and the volume below 57 Gy when the plan is
made on the program's prostate, next to the same share under the doctor's own plan; and for the doctor's
rectum and bladder the volume above 50 and 57 Gy under both plans.

Deviation from the rule fixed on 2026-11-27, recorded here and in the output: the frozen primary measure
was D98 of the doctor's prostate. D98 and D95 read exactly 0 Gy as soon as 2 to 5% of the doctor's
prostate lies outside the planning target and outside every drawn structure, so the share of volume at
57 Gy or more (secondary in the frozen rule) was reported instead.
CORRECTION 2026-11-29: the zeros are not an engine cut-off, as first written here. pyRadPlan 0.9.0
computes dose only in voxels that belong to some structure, and these plans had no body contour (audit
finding F1). The dose numbers of dose-plan-on-model-v1 and dose-pilot-v1 are therefore invalid; they are
kept for comparison and replaced by the v2 methods (dose_plan_on_model_v2.py, dose_pilot_v2.py).

Patients whose public contour volume disagrees with the authors' table (MISMATCH) are reported in and out.
Rejected plans and patients missing from either run are listed, never dropped silently.
Output: summary.json and per_patient.csv in the dose-plan-on-model-v1 folder.
Run with any Python that has numpy: python -I summarize_plan_on_model.py
"""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path("C:/Projects/data/projects/open-contour")
POM, DOC = ROOT / "dose-plan-on-model-v1", ROOT / "dose-pilot-v1"
MISMATCH = {"Prostate-AEC-036", "Prostate-AEC-118", "Prostate-AEC-046", "Prostate-AEC-014", "Prostate-AEC-129"}
rng = np.random.default_rng(0)


def med_ci(v):
    v = np.asarray(v, float)
    b = np.median(rng.choice(v, size=(2000, v.size), replace=True), axis=1)
    return {"n": int(v.size), "median": round(float(np.median(v)), 2), "ci_lo": round(float(np.percentile(b, 2.5)), 2),
            "ci_hi": round(float(np.percentile(b, 97.5)), 2), "q1": round(float(np.percentile(v, 25)), 2),
            "q3": round(float(np.percentile(v, 75)), 2), "min": round(float(v.min()), 2), "max": round(float(v.max()), 2)}


rows, left_out = [], []
for f in sorted(POM.glob("Prostate-AEC-*/dose_metrics.json")):
    r = json.loads(f.read_text())
    pid = r["patient"]
    g = DOC / pid / "dose_metrics.json"
    if not r["plan"]["plan_usable"]:
        left_out.append({"patient": pid, "why": "plan on model rejected"})
        continue
    if not g.exists():
        left_out.append({"patient": pid, "why": "no doctor's plan in dose-pilot-v1"})
        continue
    d = json.loads(g.read_text())
    if not d["plan"].get("plan_usable"):
        left_out.append({"patient": pid, "why": "doctor's plan rejected"})
        continue
    c, s, ds = r["clinical_prostate_coverage"], r["structures"], d["structures"]
    rows.append({"patient": pid, "mismatch": int(pid in MISMATCH),
                 "clinical_prostate_ml": r["volumes_ml"]["clinical_prostate"], "model_prostate_ml": r["volumes_ml"]["model_prostate"],
                 "share57_plan_on_model": round(c["share_at_or_above_57gy_pct"], 2),
                 "share57_doctors_plan": round(ds["clinical_prostate"]["v57_pct"], 2),
                 "ml_below57_plan_on_model": round(c["ml_below_57gy"], 2),
                 "d98_plan_on_model": round(c["d98_gy"], 2), "mean_plan_on_model": round(c["mean_gy"], 2),
                 **{f"{o}_{k}_{tag}": round(src[f"clinical_{o}"][k], 2) for o in ("rectum", "bladder")
                    for k in ("v50_cm3", "v57_cm3") for tag, src in (("plan_on_model", s), ("doctors_plan", ds))}})
failed = sorted(p.name[:-7] for p in POM.glob("Prostate-AEC-*.stdout") if not (POM / p.name[:-7] / "dose_metrics.json").exists())

with open(POM / "per_patient.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)


def block(sel):
    a = lambda k: np.array([r[k] for r in sel], float)  # noqa: E731
    sh, ref = a("share57_plan_on_model"), a("share57_doctors_plan")
    out = {"patients": len(sel),
           "share_of_doctors_prostate_at_57gy_or_more_pct": {"plan_on_model": med_ci(sh), "doctors_plan": med_ci(ref),
                                                             "difference_points": med_ci(sh - ref)},
           "ml_of_doctors_prostate_below_57gy": med_ci(a("ml_below57_plan_on_model")),
           "patients_with_share_below": {f"{t}pct": int((sh < t).sum()) for t in (99, 95, 90, 80)},
           "patients_d98_below_57gy_frozen_rule": int((a("d98_plan_on_model") < 57).sum()),
           "patients_d98_exactly_zero": int((a("d98_plan_on_model") == 0).sum())}
    for o in ("rectum", "bladder"):
        for k in ("v50_cm3", "v57_cm3"):
            d = a(f"{o}_{k}_plan_on_model") - a(f"{o}_{k}_doctors_plan")
            out[f"doctors_{o}_{k}_plan_on_model_minus_doctors_plan"] = {**med_ci(d), "lower": int((d < 0).sum()), "higher": int((d > 0).sum())}
    return out


summary = {"method": "dose-plan-on-model-v1", "paired_with": "dose-pilot-v1",
           "deviation": "frozen primary measure D98 reads 0 Gy in most patients; the share of volume at 57 Gy or more "
                        "(secondary in the frozen rule) is reported instead",
           "invalid": "2026-11-29: no body contour in the plan, so pyRadPlan computed dose only inside drawn structures "
                      "(audit finding F1); every dose number here is invalid and is replaced by dose-plan-on-model-v2",
           "left_out": left_out, "failed_no_result": failed,
           "all": block(rows), "without_volume_mismatch": block([r for r in rows if not r["mismatch"]])}
(POM / "summary.json").write_text(json.dumps(summary, indent=1))
print(json.dumps(summary, indent=1))
