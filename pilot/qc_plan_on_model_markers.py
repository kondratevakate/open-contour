"""QC for dose-plan-on-model-markers-v1, in levels, before anything is shown or summarised.

Level 1, automatic, every patient (written to qc/level1_checks.csv, failures listed on screen):
  a. the plan repeats dose-plan-on-model-v1: scale factor, target D2/D98 and the share of the clinical
     prostate at 57 Gy or more are equal to the first run (tolerance 0.01);
  b. the marker count and the counts inside each contour equal those of prostate-markers-v1 (same rule,
     computed by other code on another crop);
  c. counts are consistent: at_or_above <= marker_voxels, in_clinical parts add up;
  d. marker voxels inside the MODEL prostate must all be at 57 Gy or more (the plan is normalised on that
     structure), otherwise dose and CT are misaligned: checked through in_model <= at_or_above;
  e. flags, not failures: fewer than 5 marker voxels; more than 400 (prosthesis or calcification
     suspected); marker voxels outside the clinical contour.
Level 2, sheets of ALL patients, worst first inside each sheet set: qc/markers_sheet_NN.png (slice with
  most marker voxels: green at 57 Gy or more, red below) and qc/dose_sheet_NN.png (axial and sagittal dose).
Level 3 is reading every sheet by eye; the reader writes findings to qc/level3_reading.md by hand.

Run with any Python that has numpy, matplotlib, pillow: python -I qc_plan_on_model_markers.py
"""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path("C:/Projects/data/projects/open-contour")
NEW, OLD, MK = ROOT / "dose-plan-on-model-markers-v1", ROOT / "dose-plan-on-model-v1", ROOT / "edgecases-ts2.18.0-full-prostate-markers-v1"
QC = NEW / "qc"
QC.mkdir(exist_ok=True)

rows = []
for f in sorted(NEW.glob("Prostate-AEC-*/dose_metrics.json")):
    r = json.loads(f.read_text())
    pid, m, fails, flags = r["patient"], r["markers"], [], []
    o = json.loads((OLD / pid / "dose_metrics.json").read_text()) if (OLD / pid / "dose_metrics.json").exists() else None
    if o is None:
        fails.append("no first-run result")
    else:
        for name, a, b in (("scale", r["plan"]["scale_factor"], o["plan"]["scale_factor"]),
                           ("d2/d98", r["plan"]["target_d2_over_d98"], o["plan"]["target_d2_over_d98"]),
                           ("share57", r["clinical_prostate_coverage"]["share_at_or_above_57gy_pct"],
                            o["clinical_prostate_coverage"]["share_at_or_above_57gy_pct"])):
            if abs(a - b) > 0.01:
                fails.append(f"{name} {a:.3f} vs first run {b:.3f}")
    k = MK / f"{pid}.json"
    if not k.exists():
        fails.append("no prostate-markers-v1 result")
    else:
        kk = json.loads(k.read_text())
        for name in ("marker_voxels", "in_clinical", "in_model"):
            if kk.get(name) != m[name]:
                fails.append(f"{name} {m[name]} vs markers-v1 {kk.get(name)}")
    n = m["marker_voxels"]
    if m["at_or_above_57gy"] > n or m["in_clinical_at_or_above_57gy"] + m["outside_clinical_at_or_above_57gy"] != m["at_or_above_57gy"]:
        fails.append("counts inconsistent")
    below = n - m["at_or_above_57gy"]
    if below > n - m["in_model"]:
        fails.append(f"marker voxels inside the model prostate below 57 Gy ({below} below, {n - m['in_model']} outside model)")
    if n < 5:
        flags.append("fewer than 5 marker voxels")
    if n > 400:
        flags.append("more than 400 marker voxels")
    if n - m["in_clinical"] > 0:
        flags.append(f"{n - m['in_clinical']} marker voxels outside the clinical contour")
    rows.append({"patient": pid, "marker_voxels": n, "at_or_above_57gy": m["at_or_above_57gy"], "below_57gy": below,
                 "share_pct": m["share_at_or_above_57gy_pct"], "in_clinical": m["in_clinical"], "in_model": m["in_model"],
                 "share57_clinical_prostate": round(r["clinical_prostate_coverage"]["share_at_or_above_57gy_pct"], 1),
                 "fail": "; ".join(fails), "flag": "; ".join(flags)})

with open(QC / "level1_checks.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
bad = [r for r in rows if r["fail"]]
print(f"level 1: {len(rows)} patients, {len(bad)} with failures, {sum(1 for r in rows if r['flag'])} flagged")
for r in bad:
    print("  FAIL", r["patient"], r["fail"])


def sheets(name, pids, per_row, per_sheet, cell):
    for old in QC.glob(f"{name}_sheet_*.png"):
        old.unlink()
    for s in range(0, len(pids), per_sheet):
        chunk = pids[s:s + per_sheet]
        nrow = -(-len(chunk) // per_row)
        fig, ax = plt.subplots(nrow, per_row, figsize=(cell[0] * per_row, cell[1] * nrow), squeeze=False)
        for a in ax.ravel():
            a.axis("off")
        for a, pid in zip(ax.ravel(), chunk):
            a.imshow(Image.open(NEW / pid / f"{'qc_markers' if name == 'markers' else 'qc'}.png"))
        fig.subplots_adjust(left=0, right=1, top=1, bottom=0, wspace=0.01, hspace=0.01)
        fig.savefig(QC / f"{name}_sheet_{s // per_sheet + 1:02d}.png", dpi=110)
        plt.close(fig)


with_markers = sorted((r for r in rows if r["marker_voxels"] > 0), key=lambda r: (r["share_pct"], r["patient"]))
sheets("markers", [r["patient"] for r in with_markers], 4, 12, (5.2, 5.0))
sheets("dose", [r["patient"] for r in sorted(rows, key=lambda r: (r["share57_clinical_prostate"], r["patient"]))], 2, 8, (9.0, 4.4))
print("sheets:", len(list(QC.glob("markers_sheet_*.png"))), "marker,", len(list(QC.glob("dose_sheet_*.png"))), "dose, in", QC)
