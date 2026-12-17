"""Predicted rectal toxicity from the saved dose-volume histograms (method rectal-ntcp-v1).

Rules fixed on 2026-11-27, before any result was seen:
  model      Lyman-Kutcher-Burman with the QUANTEC parameters for Grade 2 or higher late rectal toxicity or
             rectal bleeding: n = 0.09, m = 0.13, TD50 = 76.9 Gy (Michalski 2010, doi:10.1016/j.ijrobp.2009.03.078);
  dose       the plans are 60 Gy in 20 fractions, the model was fitted at about 2 Gy per fraction, so every
             dose bin D is converted to EQD2 = D (D/20 + ab) / (2 + ab) with ab = 4.8 Gy, the estimate for
             late rectal toxicity from RTOG 94-06 (Tucker 2011, doi:10.1016/j.ijrobp.2010.11.080; its 68%
             interval is 0.6 to 46 Gy, so a second run with ab = 3.0 Gy and a third on physical dose are
             reported as sensitivity analyses, not as results);
  input      dvh.csv of dose-pilot-v1 (cumulative volume in % at 0.5 Gy steps, 0 to 70 Gy); the volume
             still above 70 Gy is put at 70 Gy;
  contours   clinical rectum, model rectum cut at the clinical slices, model rectum by its own rule;
  patients   plans that passed the acceptance rule of dose-pilot-v1 (plan_usable).
The LKB model works on relative volume, so a rectum drawn shorter around the target gets a higher risk
from the same dose. With n = 0.09 the risk is driven by the highest doses, which limits this, but the
effect is there and is reported next to the absolute volumes of the dose pilot, not instead of them.
This is a predicted risk from a published model, not an observed outcome.

Output: <DATA>/projects/open-contour/dose-pilot-v1-rectal-ntcp-v1/ per_patient.csv, summary.json.
Run with any Python that has numpy: python -I rectal_ntcp_v1.py
"""
import csv
import json
import math
from pathlib import Path

import numpy as np

DOSE = Path("C:/Projects/data/projects/open-contour/dose-pilot-v1")
OUT = Path("C:/Projects/data/projects/open-contour/dose-pilot-v1-rectal-ntcp-v1")
N, M, TD50, FRACTIONS = 0.09, 0.13, 76.9, 20
VARIANTS = {"eqd2_ab4.8": 4.8, "eqd2_ab3.0": 3.0, "physical": None}
CONTOURS = {"clinical": "clinical_rectum", "model_docslices": "model_rectum_docslices", "model_own_rule": "model_rectum_prostate_v1"}
OUT.mkdir(parents=True, exist_ok=True)


def ntcp(edges, cum_pct, ab):
    """LKB NTCP from a cumulative DVH (percent of volume receiving at least each dose edge)."""
    c = np.append(np.asarray(cum_pct, float) / 100.0, 0.0)
    v = c[:-1] - c[1:]  # volume fraction in [edge_i, edge_i+1); the last bin is everything at or above 70 Gy
    d = np.append((edges[:-1] + edges[1:]) / 2, edges[-1])
    if ab is not None:
        d = d * (d / FRACTIONS + ab) / (2.0 + ab)
    geud = float((v * d ** (1.0 / N)).sum() ** N)
    t = (geud - TD50) / (M * TD50)
    return geud, 0.5 * (1.0 + math.erf(t / math.sqrt(2.0)))


rows, skipped = [], []
for f in sorted(DOSE.glob("Prostate-AEC-*/dose_metrics.json")):
    r = json.loads(f.read_text())
    if not r["plan"].get("plan_usable"):
        skipped.append({"patient": r["patient"], "why": "plan rejected"})
        continue
    with open(f.parent / "dvh.csv") as fh:
        table = list(csv.DictReader(fh))
    edges = np.array([float(t["dose_gy"]) for t in table])
    row = {"patient": r["patient"]}
    for cname, col in CONTOURS.items():
        if any(t[col] == "" for t in table):
            row[f"{cname}_missing"] = 1
            continue
        cum = [float(t[col]) for t in table]
        for vname, ab in VARIANTS.items():
            g, p = ntcp(edges, cum, ab)
            row[f"{cname}_{vname}_geud"] = round(g, 2)
            row[f"{cname}_{vname}_ntcp_pct"] = round(100 * p, 3)
    rows.append(row)

keys = sorted({k for r in rows for k in r}, key=lambda k: (k != "patient", k))
with open(OUT / "per_patient.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=keys)
    w.writeheader()
    w.writerows(rows)

rng = np.random.default_rng(0)


def med_ci(v):
    v = np.asarray(v, float)
    b = np.median(rng.choice(v, size=(2000, v.size), replace=True), axis=1)
    return {"n": int(v.size), "median": float(np.median(v)), "ci_lo": float(np.percentile(b, 2.5)),
            "ci_hi": float(np.percentile(b, 97.5)), "min": float(v.min()), "max": float(v.max())}


summary = {"method": "rectal-ntcp-v1", "lkb": {"n": N, "m": M, "td50_gy": TD50}, "fractions": FRACTIONS,
           "patients": len(rows), "skipped": skipped, "variants": {}}
for vname in VARIANTS:
    s = {}
    for cname in CONTOURS:
        k = f"{cname}_{vname}_ntcp_pct"
        s[f"{cname}_ntcp_pct"] = med_ci([r[k] for r in rows if k in r])
    for cname in ("model_docslices", "model_own_rule"):
        pair = [(r[f"{cname}_{vname}_ntcp_pct"], r[f"clinical_{vname}_ntcp_pct"]) for r in rows
                if f"{cname}_{vname}_ntcp_pct" in r and f"clinical_{vname}_ntcp_pct" in r]
        d = np.array([a - b for a, b in pair])
        s[f"{cname}_minus_clinical_points"] = {**med_ci(d), "model_higher": int((d > 0).sum()),
                                                "model_lower": int((d < 0).sum()),
                                                "abs_diff_over_5_points": int((np.abs(d) > 5).sum()),
                                                "abs_diff_over_1_point": int((np.abs(d) > 1).sum())}
    summary["variants"][vname] = s
(OUT / "summary.json").write_text(json.dumps(summary, indent=1))
print(json.dumps(summary, indent=1))
