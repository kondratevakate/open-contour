"""Prostate: does a direction-dependent margin turn the model contour into the clinical one? (method prostate-margin-aniso-v1)

Follow-up of prostate-margin-sweep-v1 (uniform margin: best median Dice 0.768 at 4 mm, oracle 0.783) and of
prostate-spatial-v1 (the clinical contour exceeds the model mostly upwards and downwards).

Rules fixed on 2026-11-29, before any result of this method was seen:
  the model prostate is grown inside every axial slice by A mm (2-D distance), A = 0..6 in 1 mm steps;
  the result is then copied upwards (towards the head) by S mm and downwards by I mm, S and I in 0, 3, .. 15 mm,
  rounded to whole slices of the CT; the candidate is compared with the clinical "Prostate" by Dice.
Reported: median Dice for every (A, S, I); the single triple with the best median ("one rule for all": chosen
on the same patients, so an optimistic upper bound); the oracle (every patient their own best triple); and the
preset A=3, S=8->9, I=6 taken from the median surface distances of prostate-spatial-v1 (same patients, optimistic).
Masks and contour reading are those of prostate-clinical-style-v1 (imported). Empty contours are skipped and listed.

Output: <DATA>/projects/open-contour/edgecases-ts2.18.0-full-prostate-margin-aniso-v1/ <pid>.json, summary.json.
Usage (WSL venv): python -I prostate_margin_aniso_v1.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I leaves the script folder off sys.path
import prostate_clinical_style_v1 as S  # noqa: E402

OUT = S.DATA / "projects/open-contour/edgecases-ts2.18.0-full-prostate-margin-aniso-v1"
IN_PLANE = list(range(0, 7))
UP = DOWN = [0, 3, 6, 9, 12, 15]
PRESET = (3, 9, 6)
OUT.mkdir(parents=True, exist_ok=True)


def extend(m, up, down):
    """Copy every slice up (higher z index = towards the head, slices are sorted by z) and down by whole slices."""
    out = m.copy()
    for j in range(1, up + 1):
        out[j:] |= m[:-j]
    for j in range(1, down + 1):
        out[:-j] |= m[j:]
    return out


def one_case(pid):
    keep = {}
    base = S.one_case(pid, keep)
    if "skipped" in base:
        return base
    dz, dr, dc = keep["spacing"]
    pad = [(int(np.ceil(max(UP) / dz)) + 1,) * 2, (int(np.ceil(max(IN_PLANE) / dr)) + 1,) * 2, (int(np.ceil(max(IN_PLANE) / dc)) + 1,) * 2]
    e, t = np.pad(keep["clinical"], pad), np.pad(keep["model"], pad)
    d2 = np.stack([ndimage.distance_transform_edt(~s, sampling=(dr, dc)) if s.any() else np.full(s.shape, np.inf) for s in t])
    res = {"patient": pid, "slice_mm": round(dz, 3), "dice": {}}
    for a in IN_PLANE:
        m = d2 <= a
        for s in UP:
            for i in DOWN:
                res["dice"][f"{a},{s},{i}"] = S.dice(e, extend(m, int(round(s / dz)), int(round(i / dz))))
    return res


def summarize():
    rows = [json.loads(f.read_text()) for f in sorted(OUT.glob("Prostate-AEC-*.json"))]
    used = [r for r in rows if "skipped" not in r]
    keys = list(used[0]["dice"])
    d = np.array([[r["dice"][k] or 0.0 for k in keys] for r in used])
    med = np.median(d, 0)
    best = int(np.argmax(med))
    q = lambda v: [round(float(np.percentile(v, p)), 3) for p in (50, 25, 75)]  # noqa: E731
    pk = ",".join(map(str, PRESET))
    out = {"method": "prostate-margin-aniso-v1", "n_used": len(used), "key_order": "in_plane_mm,up_mm,down_mm",
           "skipped": [{"patient": r["patient"], "why": r["skipped"]} for r in rows if "skipped" in r],
           "no_margin_median_q1_q3": q(d[:, keys.index("0,0,0")]),
           "one_rule_for_all": {"rule": keys[best], "median_q1_q3": q(d[:, best])},
           "preset_from_spatial_v1": {"rule": pk, "median_q1_q3": q(d[:, keys.index(pk)])},
           "oracle_per_patient_median_q1_q3": q(d.max(1)),
           "patients_at_or_above_0.82": {"one_rule": int((d[:, best] >= 0.82).sum()), "oracle": int((d.max(1) >= 0.82).sum())},
           "top10_rules": [{"rule": keys[k], "median_dice": round(float(med[k]), 3)} for k in np.argsort(-med)[:10]],
           "median_dice_by_rule": {k: round(float(x), 3) for k, x in zip(keys, med)}}
    (OUT / "summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "median_dice_by_rule"}, indent=1))


if __name__ == "__main__":
    pids = sorted(p.parent.parent.name for p in S.RUN.glob("Prostate-AEC-*/ts/prostate.nii.gz"))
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
