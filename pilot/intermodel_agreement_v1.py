"""Do the open models agree with each other where they disagree with the doctor? (method intermodel-agreement-v1)

Question (Kate, 2026-11-29): why do three recent open models fail on these cases, and what do they predict?
If the models agree with each other much better than with the clinical "Prostate", they share one definition
of the object that differs from the doctor's; if they also disagree with each other, the object itself is
uncertain for them on these CTs.

Rules fixed on 2026-11-29, before any result of this method was seen:
  masks      doctor (clinical "Prostate"), totalsegmentator, cads (prostate), cads_sv (prostate + seminal vesicle),
             vista3d, voxtell (trained on this dataset: contaminated control), all on the DICOM grid, read with
             the functions and the label table of eval_open_models_v1.py (imported, not copied);
  per pair   Dice; difference of the upper end and of the lower end of the two masks along the head-foot axis,
             in mm (first minus second; upper end = highest slice with any voxel, positive = first reaches higher;
             lower end: positive = first reaches lower);
  a pair with an empty mask is skipped for that patient and counted.
Summary: median, quartiles, 5th and 95th percentile, minimum and maximum over patients, for all patients and
for the dataset's "normal" group (group column of prostate-spatial-v1/per_patient.csv).

Output: <DATA>/projects/open-contour/edgecases-intermodel-agreement-v1/ <pid>.json, summary.json.
Usage (WSL venv): OC_DATA_ROOT=/mnt/c/Projects/data python -I intermodel_agreement_v1.py
"""
import csv
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I leaves the script folder off sys.path
import eval_open_models_v1 as E  # noqa: E402  (raises if OC_DATA_ROOT is not set)

OUT = E.OC / "edgecases-intermodel-agreement-v1"
NAMES = ["doctor", "totalsegmentator", "cads", "cads_sv", "vista3d", "voxtell"]
OUT.mkdir(parents=True, exist_ok=True)


def ends_mm(m, zs):
    on = np.flatnonzero(m.any((1, 2)))
    return float(zs[on[-1]]), float(zs[on[0]])  # upper end, lower end (slices sorted by z, head = higher z)


def one_case(pid):
    _, doc, g = E.load_ct_and_clinical(pid)
    masks = {"doctor": doc}
    for name, (pat, labels, sv) in E.MODELS.items():
        path = Path(str(pat).format(pid=pid))
        if not path.exists():
            continue
        masks[name] = E.on_grid(path, labels, g)
        if sv:
            masks[name + "_sv"] = E.on_grid(path, labels + sv, g)
    res = {"patient": pid, "empty_or_missing": [n for n in NAMES if n not in masks or not masks[n].any()], "pairs": {}}
    ok = [n for n in NAMES if n not in res["empty_or_missing"]]
    ends = {n: ends_mm(masks[n], g["zs"]) for n in ok}
    for a, b in itertools.combinations(ok, 2):
        res["pairs"][f"{a}|{b}"] = {"dice": E.dice(masks[a], masks[b]),
                                    "upper_end_mm": round(ends[a][0] - ends[b][0], 2),
                                    "lower_end_mm": round(ends[b][1] - ends[a][1], 2)}
    return res


def stats(v):
    v = np.array(v, float)
    return {"n": int(v.size), **{k: round(float(np.percentile(v, p)), 3) for k, p in
                                 (("min", 0), ("p5", 5), ("q1", 25), ("median", 50), ("q3", 75), ("p95", 95), ("max", 100))}}


def summarize():
    rows = [json.loads(f.read_text()) for f in sorted(OUT.glob("Prostate-AEC-*.json"))]
    grp = {r["patient"]: r["group"] for r in csv.DictReader(open(E.OC / "edgecases-ts2.18.0-full-prostate-spatial-v1/per_patient.csv"))}
    out = {"method": "intermodel-agreement-v1", "n_patients": len(rows),
           "empty_or_missing": {r["patient"]: r["empty_or_missing"] for r in rows if r["empty_or_missing"]}}
    for label, sel in (("all", rows), ("normal", [r for r in rows if grp.get(r["patient"]) == "normal"])):
        out[label] = {}
        for a, b in itertools.combinations(NAMES, 2):
            got = [r["pairs"][f"{a}|{b}"] for r in sel if f"{a}|{b}" in r["pairs"]]
            if got:
                out[label][f"{a}|{b}"] = {k: stats([x[k] for x in got if x[k] is not None]) for k in ("dice", "upper_end_mm", "lower_end_mm")}
    (OUT / "summary.json").write_text(json.dumps(out, indent=1))
    for label in ("all", "normal"):
        print(label)
        for k, v in out[label].items():
            print(f"  {k:28s} n={v['dice']['n']:3d} Dice {v['dice']['median']:.3f} ({v['dice']['q1']:.2f}-{v['dice']['q3']:.2f})  "
                  f"upper {v['upper_end_mm']['median']:+.1f} [{v['upper_end_mm']['min']:+.0f}..{v['upper_end_mm']['max']:+.0f}]  "
                  f"lower {v['lower_end_mm']['median']:+.1f} [{v['lower_end_mm']['min']:+.0f}..{v['lower_end_mm']['max']:+.0f}]")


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
            note = "ok" if not r["empty_or_missing"] else f"empty or missing: {r['empty_or_missing']}"
        except Exception as ex:  # counted, reported, run continues
            fails.append(pid)
            note = f"FAILED: {ex}"
        eta = (time.time() - t0) / n * (len(todo) - n) / 60
        print(f"[{n}/{len(todo)}] {pid} {time.time() - t:.0f}s failures={len(fails)} ETA {eta:.0f} min  {note}", flush=True)
    summarize()
    print(f"finished: {len(todo)} run, {len(fails)} failed: {fails or 'none'}", flush=True)
    sys.exit(1 if fails else 0)
