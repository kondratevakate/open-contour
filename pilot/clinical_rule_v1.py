"""Seminal vesicles in the clinical contour, and a guideline-style rule applied to the model (method clinical-rule-v1).

Questions (Kate, 2026-11-30): how much of the seminal vesicles does the clinician include and how much does the
model; and if a contour is built from the model by a clinical rule, how close does it come to the clinical one?

Rules fixed on 2026-11-30, before any result of this method was seen:
  gland      CADS prostate (label 7) or TotalSegmentator prostate, holes filled per axial slice (CADS leaves
             holes on metal markers);
  vesicles   CADS seminal vesicle (label 8); "proximal L mm" = vesicle voxels within L mm (3-D distance) of the
             gland; L = 0, 10, 14, 22 mm and "all" (L = 10: RTOG protocols; 14 and 22: ESTRO ACROP
             intermediate and high risk, there measured in the axial plane: this 3-D reading is an approximation);
  rim        the gland grown inside every axial slice by R mm, R = 0, 3, 5 (ESTRO: 2.5 and 5 mm for
             extracapsular extension; 3 stands in for 2.5 on these voxel grids);
  candidate  (gland grown by R) or (proximal L mm of the vesicles); compared with the clinical "Prostate" (Dice).
Measured in addition, per patient: vesicle volume; share of the vesicle volume inside the clinical contour;
vesicle length = largest distance of a vesicle voxel from the gland; covered length = largest such distance among
vesicle voxels inside the clinical contour (CADS gland as the origin).
Everything is computed in a window of 60 mm around the union of the masks, on the DICOM grid, with the readers
of eval_open_models_v1.py (imported).

Output: <DATA>/projects/open-contour/edgecases-clinical-rule-v1/ <pid>.json, summary.json.
Usage (WSL venv): OC_DATA_ROOT=/mnt/c/Projects/data python -I clinical_rule_v1.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I leaves the script folder off sys.path
import eval_open_models_v1 as E  # noqa: E402  (raises if OC_DATA_ROOT is not set)

OUT = E.OC / "edgecases-clinical-rule-v1"
LENGTHS = [0, 10, 14, 22, "all"]
RIMS = [0, 3, 5]
PRESETS = {"rtog_10mm": ("10", 0), "estro_intermediate": ("14", 3), "estro_high": ("22", 5)}
OUT.mkdir(parents=True, exist_ok=True)


def fill(m):
    return np.stack([ndimage.binary_fill_holes(s) for s in m])


def one_case(pid):
    _, doc, g = E.load_ct_and_clinical(pid)
    if not doc.any():
        return {"patient": pid, "skipped": "clinical prostate contour empty"}
    cads = Path(str(E.MODELS["cads"][0]).format(pid=pid))
    ts = Path(str(E.MODELS["totalsegmentator"][0]).format(pid=pid))
    full = {"cads": E.on_grid(cads, [7], g), "sv": E.on_grid(cads, [8], g), "ts": E.on_grid(ts, None, g)}
    sp = g["spacing"]
    idx = np.argwhere(doc | full["cads"] | full["sv"] | full["ts"])
    pad = np.ceil(60.0 / np.array(sp)).astype(int)
    sl = tuple(slice(max(a - p, 0), b + p + 1) for a, b, p in zip(idx.min(0), idx.max(0), pad))
    doc, sv = doc[sl], full["sv"][sl]
    ml = float(np.prod(sp)) / 1000
    res = {"patient": pid, "clinical_ml": round(float(doc.sum() * ml), 1), "sv_ml": round(float(sv.sum() * ml), 1), "dice": {}}
    for base in ("cads", "ts"):
        gland = fill(full[base][sl])
        if not gland.any():
            res["dice"][base] = None
            continue
        d3 = ndimage.distance_transform_edt(~gland, sampling=sp)
        d2 = np.stack([ndimage.distance_transform_edt(~s, sampling=sp[1:]) if s.any() else np.full(s.shape, np.inf) for s in gland])
        if base == "cads" and sv.any():
            res["sv_share_inside_clinical"] = round(float((sv & doc).sum() / sv.sum()), 3)
            res["sv_length_mm"] = round(float(d3[sv].max()), 1)
            res["sv_covered_length_mm"] = round(float(d3[sv & doc].max()), 1) if (sv & doc).any() else 0.0
        res["dice"][base] = {f"{L},{R}": E.dice(doc, (d2 <= R) | (sv if L == "all" else sv & (d3 <= L)))
                             for L in LENGTHS for R in RIMS}
    return res


def stats(v):
    v = np.array([x for x in v if x is not None], float)
    return {"n": int(v.size), **{k: round(float(np.percentile(v, p)), 3) for k, p in
                                 (("min", 0), ("q1", 25), ("median", 50), ("q3", 75), ("max", 100))}}


def summarize():
    rows = [json.loads(f.read_text()) for f in sorted(OUT.glob("Prostate-AEC-*.json"))]
    used = [r for r in rows if "skipped" not in r]
    out = {"method": "clinical-rule-v1", "n": len(used), "n_without_cads_vesicles": sum("sv_length_mm" not in r for r in used),
           "vesicles": {k: stats([r.get(k) for r in used]) for k in ("sv_ml", "sv_share_inside_clinical", "sv_length_mm", "sv_covered_length_mm")}}
    for base in ("cads", "ts"):
        have = [r for r in used if r["dice"].get(base)]
        keys = list(have[0]["dice"][base])
        d = np.array([[r["dice"][base][k] or 0.0 for k in keys] for r in have])
        med = np.median(d, 0)
        out[base] = {"n": len(have), "median_dice_by_rule_L_R": {k: round(float(x), 3) for k, x in zip(keys, med)},
                     "best_rule": {"rule": keys[int(np.argmax(med))], **stats(d[:, int(np.argmax(med))])},
                     "presets": {n: stats(d[:, keys.index(f"{L},{R}")]) for n, (L, R) in PRESETS.items()},
                     "gland_only": stats(d[:, keys.index("0,0")]), "oracle_per_patient": stats(d.max(1))}
    (OUT / "summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    pids = sorted(p.parent.parent.name for p in (E.OC / "edgecases-ts2.18.0-full").glob("Prostate-AEC-*/ts/prostate.nii.gz"))
    todo = [p for p in pids if not (OUT / f"{p}.json").exists()]
    print(f"{len(pids) - len(todo)} done earlier, {len(todo)} to run; output {OUT}", flush=True)
    fails, t0 = [], time.time()
    for n, pid in enumerate(todo, 1):
        t = time.time()
        try:
            r = one_case(pid)
            (OUT / f"{pid}.json").write_text(json.dumps(r))
            note = r.get("skipped") or "ok"
        except Exception as ex:  # counted, reported, run continues
            fails.append(pid)
            note = f"FAILED: {ex}"
        eta = (time.time() - t0) / n * (len(todo) - n) / 60
        print(f"[{n}/{len(todo)}] {pid} {time.time() - t:.0f}s failures={len(fails)} ETA {eta:.0f} min  {note}", flush=True)
    summarize()
    print(f"finished: {len(todo)} run, {len(fails)} failed: {fails or 'none'}", flush=True)
    sys.exit(1 if fails else 0)
