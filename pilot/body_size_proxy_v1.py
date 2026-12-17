"""Body size on the planning CT as a stand-in for BMI (method body-size-proxy-v1).

The public DICOM carries no age, height or weight. Question (Kate, 2026-11-30): does the doctor's extra extent
beyond the model prostate go with body size?

Rules fixed on 2026-11-30, before any result was seen:
  slices     the axial slices within 10 mm of the centre of the clinical "Prostate" (head-foot axis);
  body       voxels above -300 HU, opened with a 5 mm square (detaches the couch), largest connected region
             per slice, holes filled;
  measures   per slice, then the median over the slices: body area (cm2), front-back and left-right width (cm),
             share of fat (-190..-30 HU) inside the body;
  flag       body touching the image border (field of view cuts the body: area is a lower bound).
Summary: Spearman correlation of every measure with the superior and inferior extent difference and the mean
in-plane surface distance of prostate-spatial-v1 (per_patient.csv), with and without flagged patients.

Output: <DATA>/projects/open-contour/edgecases-body-size-proxy-v1/ <pid>.json, summary.json.
Usage (WSL venv): OC_DATA_ROOT=/mnt/c/Projects/data python -I body_size_proxy_v1.py
"""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I leaves the script folder off sys.path
import eval_open_models_v1 as E  # noqa: E402  (raises if OC_DATA_ROOT is not set)

OUT = E.OC / "edgecases-body-size-proxy-v1"
HALF_MM, OPEN_MM = 10.0, 5.0
OUT.mkdir(parents=True, exist_ok=True)


def one_case(pid):
    ct, doc, g = E.load_ct_and_clinical(pid)
    if not doc.any():
        return {"patient": pid, "skipped": "clinical prostate contour empty"}
    dz, dr, dc = g["spacing"]
    zc = g["zs"][int(round(np.argwhere(doc)[:, 0].mean()))]
    ks = [k for k in range(len(g["zs"])) if abs(g["zs"][k] - zc) <= HALF_MM]
    st = np.ones((max(1, int(round(OPEN_MM / dr))), max(1, int(round(OPEN_MM / dc)))), bool)
    per = []
    for k in ks:
        lab, n = ndimage.label(ndimage.binary_opening(ct[k] > -300, st))
        if not n:
            continue
        body = ndimage.binary_fill_holes(lab == 1 + int(np.argmax(ndimage.sum(np.ones_like(lab), lab, range(1, n + 1)))))
        rr, cc = np.where(body.any(1))[0], np.where(body.any(0))[0]
        per.append((body.sum() * dr * dc / 100, (rr[-1] - rr[0] + 1) * dr / 10, (cc[-1] - cc[0] + 1) * dc / 10,
                    float(((ct[k] >= -190) & (ct[k] <= -30) & body).sum() / body.sum()),
                    bool(body[0].any() or body[-1].any() or body[:, 0].any() or body[:, -1].any())))
    a = np.array(per, float)
    return {"patient": pid, "slices": len(per), "body_area_cm2": round(float(np.median(a[:, 0])), 1),
            "front_back_cm": round(float(np.median(a[:, 1])), 1), "left_right_cm": round(float(np.median(a[:, 2])), 1),
            "fat_share": round(float(np.median(a[:, 3])), 3), "touches_border": bool(a[:, 4].any())}


def summarize():
    rows = [json.loads(f.read_text()) for f in sorted(OUT.glob("Prostate-AEC-*.json"))]
    used = {r["patient"]: r for r in rows if "skipped" not in r}
    sp = {r["patient"]: r for r in csv.DictReader(open(E.OC / "edgecases-ts2.18.0-full-prostate-spatial-v1/per_patient.csv"))
          if r["superior_extent_difference_mm"] not in ("", "nan")}
    pids = sorted(set(used) & set(sp))
    ys = {"up_extent_mm": [float(sp[p]["superior_extent_difference_mm"]) for p in pids],
          "down_extent_mm": [float(sp[p]["inferior_extent_difference_mm"]) for p in pids],
          "in_plane_surface_mm": [np.mean([float(sp[p][d + "_surface_median_mm"]) for d in ("anterior", "posterior", "left", "right")]) for p in pids]}
    full = np.array([not used[p]["touches_border"] for p in pids])
    out = {"method": "body-size-proxy-v1", "n": len(pids), "n_touching_border": int((~full).sum()),
           "touching_border": [p for p, f in zip(pids, full) if not f], "ranges": {}, "spearman": {}}
    for m in ("body_area_cm2", "front_back_cm", "left_right_cm", "fat_share"):
        x = np.array([used[p][m] for p in pids])
        out["ranges"][m] = [round(float(np.percentile(x, q)), 3) for q in (0, 25, 50, 75, 100)]
        out["spearman"][m] = {}
        for yn, y in ys.items():
            y = np.array(y)
            out["spearman"][m][yn] = {"all": [round(float(v), 3) for v in spearmanr(x, y)],
                                      "not_touching_border": [round(float(v), 3) for v in spearmanr(x[full], y[full])]}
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
