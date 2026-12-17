"""Figure 1 of the AIinRT 2027 abstract, version 3: four panels in one image (figure3.png), built from saved
run artifacts only. Earlier figures (figure1.png, figure2.png, example_panel.png) are left untouched.

  a  one patient, sagittal plane through the centre of the clinical "Prostate": recomputed dose
     (dose-plan-on-model-v2), 57 Gy isodose, clinical contour, TotalSegmentator prostate, and the implanted
     markers (CT voxels of 2000 HU or more within 7 mm of either contour, all projected onto the plane).
     Case by a fixed rule, not a visual pick (see the code of panel a).
  b  share of implanted markers inside each contour (open-models-v1, object centroid inside; patients with at
     least 2 markers, seed patients excluded).
  c  Dice against the clinician when the TotalSegmentator contour is grown by one margin in all directions
     (prostate-margin-sweep-v1): median and quartiles over patients.
  d  near-minimum dose of the clinical prostate under a plan made on the model contour plus 7 mm
     (dose-plan-on-model-v2) against how far the clinical contour reaches cranially beyond the model
     (prostate-spatial-v1); patients labelled "Prostate hypertrophy" by the dataset authors in a second colour.
Colours: orange = clinical and blue = model in panel a; they are not reused for other meanings.
Run in the WSL venv: python -I make_figure_v3.py
"""
import csv
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy import ndimage

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "pilot"))  # python -I leaves script folders off sys.path
import prostate_clinical_style_v1 as S  # noqa: E402

os.environ["OC_DATA_ROOT"] = str(S.DATA)  # eval_open_models_v1 refuses to run without an explicit data root
import eval_open_models_v1 as E  # noqa: E402

OC = S.DATA / "projects/open-contour"
CLIN, MODEL, DOT, HYP, LINE = "#E07B00", "#1F5FBF", "#555555", "#8E44AD", "#C00000"
RNG = np.random.default_rng(0)
RX_MIN_GY = 57.0

sp = {r["patient"]: r for r in csv.DictReader(open(OC / "edgecases-ts2.18.0-full-prostate-spatial-v1/per_patient.csv"))
      if r["superior_extent_difference_mm"] not in ("", "nan")}
inter = [json.loads(f.read_text()) for f in sorted((OC / "edgecases-intermodel-agreement-v1").glob("Prostate-AEC-*.json"))]
sweep = [json.loads(f.read_text()) for f in sorted((OC / "edgecases-ts2.18.0-full-prostate-margin-sweep-v1").glob("Prostate-AEC-*.json"))]
sweep = [r for r in sweep if "skipped" not in r]
dose = {d["patient"]: d for d in (json.loads(f.read_text()) for f in sorted((OC / "dose-plan-on-model-v2").glob("Prostate-AEC-*/dose_metrics.json")))}

plt.rcParams.update({"font.size": 7.5, "font.family": "DejaVu Sans", "axes.linewidth": 0.6})
fig, ax = plt.subplots(2, 2, figsize=(6.6, 4.9), gridspec_kw={"wspace": 0.42, "hspace": 0.5})
ax = ax.ravel()

# ---- a: one patient, sagittal, with the recomputed dose and the implanted markers
# Case by a fixed rule, not a visual pick: among patients with a dose result and implanted markers (no seed
# patients: at most 6 metal objects in open-models-v1), the one whose share of the clinical prostate at 57 Gy
# or more is closest to the cohort median; ties broken by D98 closest to the median.
om = {p.stem: json.loads(p.read_text()) for p in (OC / "edgecases-open-models-v1").glob("Prostate-AEC-*.json")}
share = {p: dose[p]["clinical_prostate_coverage"]["share_at_or_above_57gy_pct"] for p in dose if p in sp}
d98all = {p: dose[p]["clinical_prostate_coverage"]["d98_gy"] for p in share}
ms, m98 = np.median(list(share.values())), np.median(list(d98all.values()))
# patients whose public contour disagrees with the authors' table (E.TABLE_MISMATCH) are not used as the example
cand = [p for p in share if 0 < om.get(p, {}).get("metal_objects", 0) <= 6 and p not in E.TABLE_MISMATCH]
pid = min(cand, key=lambda p: (round(abs(share[p] - ms), 1), abs(d98all[p] - m98)))
ct, doc, g = E.load_ct_and_clinical(pid)
ts = E.on_grid(OC / f"edgecases-ts2.18.0-full/{pid}/ts/prostate.nii.gz", None, g)
z = np.load(OC / f"dose-plan-on-model-v2/{pid}/dose_crop.npz")
(z0, r0, c0), dd = (int(v) for v in z["origin_zyx"]), z["dose"].astype(np.float32)
box = tuple(slice(o, o + n) for o, n in zip((z0, r0, c0), dd.shape))
ct, doc, ts = ct[box], doc[box], ts[box]
dz, dr, dc = g["spacing"]
near = ndimage.distance_transform_edt(~(doc | ts), sampling=(dz, dr, dc)) <= 7.0
metal = (ct >= 2000) & near  # marker rule of prostate-markers-v1
col = int(round(np.argwhere(doc)[:, 2].mean()))
flip = lambda a: a[:, :, col][::-1]  # noqa: E731  head at the top
ax[0].imshow(np.clip((flip(ct) + 160) / 400, 0, 1), cmap="gray", aspect=dz / dr, interpolation="bilinear")
im = ax[0].imshow(np.ma.masked_less(flip(dd), 6.0), cmap="turbo", vmin=0, vmax=63, alpha=0.45, aspect=dz / dr, interpolation="bilinear")
ax[0].contour(flip(dd), [RX_MIN_GY], colors="white", linewidths=0.9, linestyles="--")
ax[0].contour(flip(doc), [0.5], colors=CLIN, linewidths=1.2)
ax[0].contour(flip(ts), [0.5], colors=MODEL, linewidths=1.2)
mz, mr = np.nonzero(metal.any(2)[::-1])  # all marker voxels projected onto the sagittal plane
ax[0].scatter(mr, mz, s=3, marker="s", facecolor="white", edgecolor="black", linewidths=0.4, zorder=4)
ax[0].set_xticks([])
ax[0].set_yticks([])
cb = fig.colorbar(im, ax=ax[0], fraction=0.045, pad=0.02)
cb.ax.set_title("Gy", fontsize=6.5)
cb.ax.tick_params(labelsize=6)
ax[0].legend(handles=[Line2D([], [], color=CLIN, lw=1.2, label="clinical"), Line2D([], [], color=MODEL, lw=1.2, label="model"),
                      Line2D([], [], color="white", lw=1.0, ls="--", label="57 Gy"),
                      Line2D([], [], color="white", marker="s", ms=3, mec="black", mew=0.4, lw=0, label="markers")],
             loc="lower right", fontsize=6, frameon=True, facecolor="#444444", labelcolor="white", framealpha=0.8, borderpad=0.3, handlelength=1.4)
ax[0].set_title("a  One patient, sagittal", loc="left", fontweight="bold", fontsize=8)
up, down = float(sp[pid]["superior_extent_difference_mm"]), float(sp[pid]["inferior_extent_difference_mm"])
mk = dose[pid].get("markers", {})
ratio, dice = {pid: float(sp[pid]["volume_ratio"])}, {pid: float(sp[pid]["dice"])}


# ---- b: implanted markers inside each contour
# Metal objects of open-models-v1 (centroid inside the contour), patients with at least 2 objects, seed patients
# excluded. CADS is not shown: its masks leave out the metal voxels themselves.
met = [r for r in om.values() if "models" in r and r["metal_objects"] >= 2 and not r["seed_patient"]]
def inside(key, grow=0.0):  # share of marker centers inside the contour, or within grow mm of it (saved signed distance)
    if grow:
        return 100 * np.mean([x <= grow for r in met for x in r["models"][key]["v2_object_signed_dist_mm"]])
    return 100 * np.mean([x for r in met for x in r["models"][key]["v2_object_inside"]])


bars = [("clinical", 0, "clinical", CLIN, 1.0), ("totalsegmentator", 0, "Total-\nSegmen-\ntator", MODEL, 1.0),
        ("totalsegmentator", 5, "same\n+5 mm", MODEL, 0.45), ("vista3d", 0, "VISTA3D", DOT, 1.0), ("voxtell", 0, "VoxTell\n(trained\non it)", "#AAAAAA", 1.0)]
for i, (key, grow, name, c, al) in enumerate(bars):
    v = inside(key, grow)
    ax[1].bar(i, v, width=0.62, color=c, alpha=al)
    ax[1].text(i, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=7)
ax[1].set_xticks(range(len(bars)), [b[2] for b in bars], fontsize=6.5)
ax[1].set_ylim(0, 112)
ax[1].set_yticks([0, 25, 50, 75, 100])
ax[1].set_ylabel("Markers inside contour (%)")
ax[1].set_title("b  Implanted markers", loc="left", fontweight="bold", fontsize=8)
n_marker_objects = sum(len(r["models"]["clinical"]["v2_object_inside"]) for r in met)

# ---- c: one margin for all
mm = sorted(int(k) for k in sweep[0]["grow_model"])
d = np.array([[r["grow_model"][str(k)]["dice"] or 0.0 for k in mm] for r in sweep])
med, q1, q3 = np.median(d, 0), np.percentile(d, 25, 0), np.percentile(d, 75, 0)
ax[2].fill_between(mm, q1, q3, color=DOT, alpha=0.2, lw=0)
ax[2].plot(mm, med, color="black", lw=1)
best = int(np.argmax(med))
ax[2].scatter([mm[best]], [med[best]], s=14, color="black", zorder=3)
ax[2].annotate(f"best: {mm[best]} mm, {med[best]:.2f}", (mm[best], med[best]), (mm[best] - 3.6, med[best] + 0.16), fontsize=6.5,
               arrowprops={"arrowstyle": "-", "lw": 0.5})
ax[2].axvline(7, color=LINE, lw=0.8, ls=":")
ax[2].text(7.3, 0.06, "planning margin 7 mm", color=LINE, fontsize=6.5)
ax[2].set_ylim(0, 1.09)
ax[2].set_yticks([0, 0.25, 0.5, 0.75, 1])
ax[2].set_xticks([0, 5, 10, 15])
ax[2].set_xlabel("Margin added to model (mm)")
ax[2].set_ylabel("Dice vs clinical")
ax[2].set_title("c  One margin for all", loc="left", fontweight="bold", fontsize=8)

# ---- d: dose
dp = sorted(set(dose) & set(sp))
x = np.array([float(sp[p]["superior_extent_difference_mm"]) for p in dp])
y = np.array([dose[p]["clinical_prostate_coverage"]["d98_gy"] for p in dp])
hyp = np.array(["Prostate hypertrophy" in sp[p]["variant_classes"] for p in dp])
ax[3].scatter(x[~hyp], y[~hyp], s=6, c=DOT, alpha=0.75, lw=0, label="other")
ax[3].scatter(x[hyp], y[hyp], s=6, c=HYP, alpha=0.85, lw=0, label="hypertrophy")
ax[3].axhline(RX_MIN_GY, color=LINE, lw=0.8, ls=":")
ax[3].text(x.max(), RX_MIN_GY + 1.5, "57 Gy = 95% of prescription", color=LINE, fontsize=6.5, ha="right")
ax[3].set_ylim(0, 68)
ax[3].set_xlabel("Clinical contour beyond model, cranially (mm)")
ax[3].set_ylabel("Clinical prostate D98% (Gy)")
ax[3].legend(loc="center right", fontsize=6.5, frameon=False, handletextpad=0.1, borderpad=0.1)
ax[3].set_title("d  Recomputed dose, plan on model + 7 mm", loc="left", fontweight="bold", fontsize=8)

fig.savefig(HERE / "figure3.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
info = {"example_case": pid, "n_with_prostate": len(sp), "example_ratio": round(ratio[pid], 2), "example_dice": round(dice[pid], 2),
        "example_up_mm": up, "example_down_mm": down, "example_d98_gy": d98all[pid], "example_share_57_pct": share[pid],
        "example_marker_voxels": mk.get("marker_voxels"), "example_marker_voxels_at_57": mk.get("at_or_above_57gy"), "n_dose": len(dp), "n_hypertrophy_in_dose": int(hyp.sum()),
        "n_marker_patients": len(met), "n_marker_objects": n_marker_objects}
(HERE / "figure3.json").write_text(json.dumps(info, indent=1))
print(json.dumps(info))
