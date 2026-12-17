"""Check which prostate contour contains the implanted markers (method prostate-markers-v1).

Fiducial markers and seeds are placed inside the prostate gland, so they are an anatomical check that does
not depend on either contour: a contour that leaves markers outside misses part of the gland.
Rule fixed on 2026-11-26 before any result: a marker voxel is a CT voxel of 2000 HU or more that lies
within the clinical "Prostate" grown by 7 mm or within the model prostate grown by 7 mm (the search region,
the same for both contours). For each patient: number of marker voxels in the search region, and the share
of them inside the clinical contour and inside the model contour (as is). Patients without marker voxels
are counted and reported. Limits: metal artefacts near hip prostheses and dense calcifications can pass
the threshold; the patient list is kept so that such cases can be looked at.

Usage (WSL venv): python -I check_markers_in_prostate.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I leaves the script folder off sys.path
import prostate_clinical_style_v1 as M  # noqa: E402

OUT = M.OUT.parent / "edgecases-ts2.18.0-full-prostate-markers-v1"
OUT.mkdir(parents=True, exist_ok=True)
HU_MIN = 2000.0

pids = sorted(p.stem for p in M.OUT.glob("Prostate-AEC-*.json"))
rows, fails, t0 = [], [], time.time()
for i, pid in enumerate(pids, 1):
    f = OUT / f"{pid}.json"
    if f.exists():
        rows.append(json.loads(f.read_text()))
        continue
    try:
        keep = {}
        r = M.one_case(pid, keep=keep)
        if "skipped" in r:
            row = {"patient": pid, "skipped": r["skipped"]}
        else:
            e, t, sp = keep["clinical"], keep["model"], keep["spacing"]
            region = (ndimage.distance_transform_edt(~e, sampling=sp) <= M.MARGIN_MM) | keep["grown"]
            mk = (keep["ct"] >= HU_MIN) & region
            n = int(mk.sum())
            row = {"patient": pid, "marker_voxels": n,
                   "in_clinical": int((mk & e).sum()), "in_model": int((mk & t).sum()),
                   "in_both": int((mk & e & t).sum()), "in_neither": int((mk & ~e & ~t).sum())}
        f.write_text(json.dumps(row))
        rows.append(row)
    except Exception as ex:  # listed, run continues
        fails.append(pid)
        row = {"patient": pid, "failed": str(ex)}
    eta = (time.time() - t0) / i * (len(pids) - i) / 60
    print(f"[{i}/{len(pids)}] {pid} ETA {eta:.0f} min {row}", flush=True)

used = [r for r in rows if r.get("marker_voxels", 0) >= 5]
tot = {k: int(sum(r[k] for r in used)) for k in ("marker_voxels", "in_clinical", "in_model", "in_both", "in_neither")}
share_c = np.array([r["in_clinical"] / r["marker_voxels"] for r in used])
share_m = np.array([r["in_model"] / r["marker_voxels"] for r in used])
summary = {"method": "prostate-markers-v1", "hu_min": HU_MIN, "patients": len(rows),
           "patients_with_5_or_more_marker_voxels": len(used), "failed": fails, "totals": tot,
           "median_share_in_clinical": float(np.median(share_c)) if used else None,
           "median_share_in_model": float(np.median(share_m)) if used else None,
           "patients_clinical_share_higher": int((share_c > share_m).sum()),
           "patients_model_share_higher": int((share_m > share_c).sum()),
           "patients_equal": int((share_m == share_c).sum())}
(OUT / "summary.json").write_text(json.dumps(summary, indent=1))
print(json.dumps(summary, indent=1))
sys.exit(1 if fails else 0)
