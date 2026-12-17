"""Muscle size on the planning CT as a stand-in for muscle mass (method muscle-proxy-v1).

Question (Kate, 2026-11-30): does the doctor's extra extent beyond the model prostate go with the patient's
muscle mass, as opposed to body size (body-size-proxy-v1 found no link with body size)?

Rules fixed on 2026-11-30, before any result was seen:
  muscles    TotalSegmentator 2.18.0 masks already on disk: gluteus maximus, medius, minimus and iliopsoas,
             left and right (the model's own labels, not checked by a clinician);
  slices     axial slices within 10 mm of the centre of the model prostate (head-foot axis);
  measures   muscle cross-section per slice summed over the eight masks, median over the slices (cm2);
             the same for the gluteus maximus alone; total gluteus maximus volume (ml), flagged when the
             mask touches the first or last slice of the scan (cut by the scan range: lower bound);
             muscle share = muscle cross-section / body cross-section of body-size-proxy-v1.
Summary: Spearman correlation of every measure with the superior and inferior extent difference and the mean
in-plane surface distance of prostate-spatial-v1 (per_patient.csv).

Output: <DATA>/projects/open-contour/edgecases-muscle-proxy-v1/ <pid>.json, summary.json.
Usage (WSL venv): python -I muscle_proxy_v1.py
"""
import csv
import json
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.stats import spearmanr

DATA = Path("/mnt/c/Projects/data")
OC = DATA / "projects/open-contour"
RUN = OC / "edgecases-ts2.18.0-full"
OUT = OC / "edgecases-muscle-proxy-v1"
HALF_MM = 10.0
MUSCLES = [f"{m}_{s}" for m in ("gluteus_maximus", "gluteus_medius", "gluteus_minimus", "iliopsoas") for s in ("left", "right")]
OUT.mkdir(parents=True, exist_ok=True)


def one_case(pid):
    ts = RUN / pid / "ts"
    img = nib.as_closest_canonical(nib.load(ts / "prostate.nii.gz"))  # RAS: third axis runs foot to head
    pro = np.asanyarray(img.dataobj) > 0
    if not pro.any():
        return {"patient": pid, "skipped": "model prostate empty"}
    dx, dy, dz = (float(v) for v in img.header.get_zooms()[:3])
    kc = np.argwhere(pro)[:, 2].mean()
    ks = [k for k in range(pro.shape[2]) if abs(k - kc) * dz <= HALF_MM]
    area = np.zeros(len(ks))
    gmax_area, gmax_ml, cut = np.zeros(len(ks)), 0.0, False
    for m in MUSCLES:
        a = np.asanyarray(nib.as_closest_canonical(nib.load(ts / f"{m}.nii.gz")).dataobj) > 0
        per = a[:, :, ks].sum((0, 1)) * dx * dy / 100
        area += per
        if m.startswith("gluteus_maximus"):
            gmax_area += per
            gmax_ml += float(a.sum() * dx * dy * dz / 1000)
            cut |= bool(a[:, :, 0].any() or a[:, :, -1].any())
    return {"patient": pid, "slices": len(ks), "muscle_area_cm2": round(float(np.median(area)), 1),
            "gluteus_maximus_area_cm2": round(float(np.median(gmax_area)), 1),
            "gluteus_maximus_ml": round(gmax_ml, 0), "gluteus_maximus_cut_by_scan": cut}


def summarize():
    rows = {r["patient"]: r for r in (json.loads(f.read_text()) for f in sorted(OUT.glob("Prostate-AEC-*.json"))) if "skipped" not in r}
    sp = {r["patient"]: r for r in csv.DictReader(open(OC / "edgecases-ts2.18.0-full-prostate-spatial-v1/per_patient.csv"))
          if r["superior_extent_difference_mm"] not in ("", "nan")}
    body = {p.stem: json.loads(p.read_text()) for p in (OC / "edgecases-body-size-proxy-v1").glob("Prostate-AEC-*.json")}
    pids = sorted(set(rows) & set(sp))
    ys = {"up_extent_mm": np.array([float(sp[p]["superior_extent_difference_mm"]) for p in pids]),
          "down_extent_mm": np.array([float(sp[p]["inferior_extent_difference_mm"]) for p in pids]),
          "in_plane_surface_mm": np.array([np.mean([float(sp[p][d + "_surface_median_mm"]) for d in ("anterior", "posterior", "left", "right")]) for p in pids]),
          "model_prostate_ml": np.array([float(sp[p]["model_ml"]) for p in pids])}
    xs = {m: np.array([rows[p][m] for p in pids], float) for m in ("muscle_area_cm2", "gluteus_maximus_area_cm2", "gluteus_maximus_ml")}
    xs["muscle_share_of_body"] = np.array([rows[p]["muscle_area_cm2"] / body[p]["body_area_cm2"] if p in body and "body_area_cm2" in body[p] else np.nan for p in pids])
    whole = np.array([not rows[p]["gluteus_maximus_cut_by_scan"] for p in pids])
    out = {"method": "muscle-proxy-v1", "n": len(pids), "n_gluteus_maximus_cut_by_scan": int((~whole).sum()), "ranges": {}, "spearman_rho_p": {}}
    for m, x in xs.items():
        ok = ~np.isnan(x) & (whole if m == "gluteus_maximus_ml" else True)
        out["ranges"][m] = {"n": int(ok.sum()), "min_q1_median_q3_max": [round(float(np.percentile(x[ok], q)), 3) for q in (0, 25, 50, 75, 100)]}
        out["spearman_rho_p"][m] = {yn: [round(float(v), 3) for v in spearmanr(x[ok], y[ok])] for yn, y in ys.items()}
    (OUT / "summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    pids = sorted(p.parent.parent.name for p in RUN.glob("Prostate-AEC-*/ts/prostate.nii.gz"))
    todo = [p for p in pids if not (OUT / f"{p}.json").exists()]
    print(f"{len(pids) - len(todo)} done earlier, {len(todo)} to run; output {OUT}", flush=True)
    fails, t0 = [], time.time()
    for n, pid in enumerate(todo, 1):
        try:
            r = one_case(pid)
            (OUT / f"{pid}.json").write_text(json.dumps(r))
            note = r.get("skipped") or "ok"
        except Exception as ex:  # counted, reported, run continues
            fails.append(pid)
            note = f"FAILED: {ex}"
        if note != "ok" or n % 20 == 0:
            print(f"[{n}/{len(todo)}] {pid} failures={len(fails)} ETA {(time.time() - t0) / n * (len(todo) - n) / 60:.0f} min  {note}", flush=True)
    summarize()
    print(f"finished: {len(todo)} run, {len(fails)} failed: {fails or 'none'}", flush=True)
    sys.exit(1 if fails else 0)
