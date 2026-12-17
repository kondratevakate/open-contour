"""Summary of the dose pilot across patients (method dose-pilot-v1).

Reads every <DATA>/projects/open-contour/dose-pilot-v1/<patient>/dose_metrics.json and reports, for the
patients whose plan passed the acceptance rule (target D2/D98 below 1.25):
  - per patient: model minus clinical for rectum and bladder, absolute volume above 40, 50, 57, 60 Gy
    (cm3, the primary measure) and mean dose;
  - across patients: median, range, and how many patients have the program's value above or below the
    doctor's (the direction matters because the sign depended on the measure in the first patient).
Rejected plans are counted and listed, never dropped silently.
Output: summary.json and summary.csv next to the patient folders. No inference beyond counts and ranges:
this is a pilot of the method on a small fixed set.
Run with any Python that has numpy: python -I summarize_dose_pilot.py
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("C:/Projects/data/projects/open-contour/dose-pilot-v1")
PAIRS = {"rectum, program in doctor's slices": ("model_rectum_docslices", "clinical_rectum"),
         "rectum, program's own rule": ("model_rectum_prostate_v1", "clinical_rectum"),
         "bladder": ("model_bladder", "clinical_bladder")}
KEYS = ("v40_cm3", "v50_cm3", "v57_cm3", "v60_cm3", "mean_gy")

files = sorted(ROOT.glob("Prostate-AEC-*/dose_metrics.json"))
used, rejected, rows = [], [], []
for f in files:
    r = json.loads(f.read_text())
    if not r["plan"].get("plan_usable"):
        rejected.append({"patient": r["patient"], "target_d2_over_d98": r["plan"].get("target_d2_over_d98")})
        continue
    used.append(r["patient"])
    s = r["structures"]
    for label, (m, c) in PAIRS.items():
        if s.get(m) and s.get(c):
            row = {"patient": r["patient"], "comparison": label}
            for k in KEYS:
                row[f"clinical_{k}"] = round(s[c][k], 2)
                row[f"model_{k}"] = round(s[m][k], 2)
                row[f"diff_{k}"] = round(s[m][k] - s[c][k], 2)
            row["clinical_ml"], row["model_ml"] = s[c]["ml"], s[m]["ml"]
            rows.append(row)

summary = {"method": "dose-pilot-v1", "patients_with_results": len(files), "plans_used": len(used),
           "plans_rejected": rejected, "patients_used": used, "by_comparison": {}}
for label in PAIRS:
    sub = [r for r in rows if r["comparison"] == label]
    out = {"n": len(sub)}
    for k in KEYS:
        d = np.array([r[f"diff_{k}"] for r in sub])
        if d.size:
            out[k] = {"median_diff": float(np.median(d)), "min": float(d.min()), "max": float(d.max()),
                      "program_higher": int((d > 0).sum()), "program_lower": int((d < 0).sum()),
                      "equal": int((d == 0).sum())}
    summary["by_comparison"][label] = out

(ROOT / "summary.json").write_text(json.dumps(summary, indent=1))
if rows:
    with open(ROOT / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
print(json.dumps(summary, indent=1))
