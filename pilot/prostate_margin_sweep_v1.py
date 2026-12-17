"""Prostate: can a uniform margin turn the model contour into the clinical one? (method prostate-margin-sweep-v1)

Question (Kate, 2026-11-29): the doctor draws more than the model; planning adds a standard margin anyway.
If the difference were a uniform offset, growing the model contour by some N mm (or shrinking the doctor's
by N mm) would bring Dice close to the level of a model trained on these contours.

Rules fixed on 2026-11-29, before any result was seen:
  grow_model     model prostate grown isotropically by N mm, N = 0..15 in 1 mm steps, compared with the
                 clinical "Prostate";
  shrink_doctor  clinical "Prostate" shrunk isotropically by N mm, N = 0..10, compared with the model prostate.
Reported per rule: median Dice and median volume ratio at every N; the single N with the best median Dice
("one margin for all": chosen on the same patients, so an optimistic upper bound); and the oracle, where
every patient gets their own best N (upper bound of any uniform-margin rule).
TotalSegmentator 2.18.0 masks and the reading of contours are those of prostate-clinical-style-v1
(imported, not copied). Patients with an empty clinical or model prostate are skipped and listed.

Output: <DATA>/projects/open-contour/edgecases-ts2.18.0-full-prostate-margin-sweep-v1/ <pid>.json, summary.json.
Usage (WSL venv): python -I prostate_margin_sweep_v1.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I leaves the script folder off sys.path
import prostate_clinical_style_v1 as S  # noqa: E402

OUT = S.DATA / "projects/open-contour/edgecases-ts2.18.0-full-prostate-margin-sweep-v1"
GROW = list(range(0, 16))
SHRINK = list(range(0, 11))
OUT.mkdir(parents=True, exist_ok=True)


def one_case(pid):
    keep = {}
    base = S.one_case(pid, keep)
    if "skipped" in base:
        return base
    spacing = keep["spacing"]
    pad = [(int(np.ceil(max(GROW) / s)) + 1,) * 2 for s in spacing]  # masks are empty outside the crop
    e, t = np.pad(keep["clinical"], pad), np.pad(keep["model"], pad)
    ml = float(np.prod(spacing)) / 1000
    d_out = ndimage.distance_transform_edt(~t, sampling=spacing)  # mm outside the model
    d_in = ndimage.distance_transform_edt(e, sampling=spacing)  # mm inside the clinical contour
    res = {"patient": pid, "clinical_ml": round(float(e.sum() * ml), 1), "model_ml": round(float(t.sum() * ml), 1),
           "grow_model": {}, "shrink_doctor": {}}
    for n in GROW:
        m = d_out <= n
        res["grow_model"][str(n)] = {"dice": S.dice(e, m), "volume_ratio_candidate_over_clinical": float(m.sum() / e.sum())}
    for n in SHRINK:
        m = d_in > n
        res["shrink_doctor"][str(n)] = {"dice": S.dice(m, t), "volume_ratio_candidate_over_model": float(m.sum() / t.sum())}
    return res


def summarize():
    rows = [json.loads(f.read_text()) for f in sorted(OUT.glob("Prostate-AEC-*.json"))]
    used = [r for r in rows if "skipped" not in r]
    out = {"method": "prostate-margin-sweep-v1", "n_used": len(used),
           "skipped": [{"patient": r["patient"], "why": r["skipped"]} for r in rows if "skipped" in r]}
    for rule, ns, vkey in (("grow_model", GROW, "volume_ratio_candidate_over_clinical"),
                           ("shrink_doctor", SHRINK, "volume_ratio_candidate_over_model")):
        d = np.array([[r[rule][str(n)]["dice"] or 0.0 for n in ns] for r in used])
        v = np.array([[r[rule][str(n)][vkey] for n in ns] for r in used])
        med = np.median(d, 0)
        best = int(np.argmax(med))
        out[rule] = {"median_dice_by_mm": {str(n): round(float(x), 3) for n, x in zip(ns, med)},
                     "median_volume_ratio_by_mm": {str(n): round(float(x), 2) for n, x in zip(ns, np.median(v, 0))},
                     "one_margin_for_all": {"mm": ns[best], "median_dice": round(float(med[best]), 3),
                                            "q1": round(float(np.percentile(d[:, best], 25)), 3),
                                            "q3": round(float(np.percentile(d[:, best], 75)), 3)},
                     "oracle_per_patient": {"median_dice": round(float(np.median(d.max(1))), 3),
                                            "q1": round(float(np.percentile(d.max(1), 25)), 3),
                                            "q3": round(float(np.percentile(d.max(1), 75)), 3),
                                            "best_mm_median": float(np.median(np.array(ns)[d.argmax(1)])),
                                            "best_mm_q1": float(np.percentile(np.array(ns)[d.argmax(1)], 25)),
                                            "best_mm_q3": float(np.percentile(np.array(ns)[d.argmax(1)], 75))}}
    (OUT / "summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    pids = sorted(p.parent.parent.name for p in S.RUN.glob("Prostate-AEC-*/ts/prostate.nii.gz"))
    todo = [p for p in pids if not (OUT / f"{p}.json").exists()]
    print(f"{len(pids) - len(todo)} done earlier, {len(todo)} to run; output {OUT}", flush=True)
    fails, t0 = [], time.time()
    for i, pid in enumerate(todo, 1):
        t = time.time()
        try:
            r = one_case(pid)
            (OUT / f"{pid}.json").write_text(json.dumps(r, indent=1))
            note = r.get("skipped") or "ok"
        except Exception as e:  # counted, reported, run continues
            fails.append(pid)
            note = f"FAILED: {e}"
        eta = (time.time() - t0) / i * (len(todo) - i) / 60
        print(f"[{i}/{len(todo)}] {pid} {time.time() - t:.0f}s failures={len(fails)} ETA {eta:.0f} min  {note}", flush=True)
    summarize()
    print(f"finished: {len(todo)} run, {len(fails)} failed: {fails or 'none'}", flush=True)
    sys.exit(1 if fails else 0)
