"""QC sheet for one WORD case: doctors' labels vs TotalSegmentator 2.18.0 (task total), both in NIfTI.

WORD labels (dataset.json): 10 colon, 13 rectum, 14 bladder, 15/16 femoral heads. WORD has no prostate label.
Program rectum is built with rule "bone-v1" (see qc_rectum_rule.py): the program's colon mask between the lower
edge of the hip bones and the lower edge of the sacroiliac joints, piece connected to the lowest colon voxel.
The doctor's contour is not used to build the program's rectum.

Usage: python -I qc_word_case.py <case_id> <image.nii.gz> <label.nii.gz> <ts_dir> <out_png>
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from scipy import ndimage

case, img_p, lab_p, ts_dir, out_png = sys.argv[1:6]
RULE = "bone-v1"


def canon(path):
    """Load as RAS+ so that axis 2 grows towards the head and voxel grids can be compared directly."""
    return nib.as_closest_canonical(nib.load(path))


img, lab = canon(img_p), canon(lab_p)
ct = np.asanyarray(img.dataobj).astype(np.float32)
L = np.asanyarray(lab.dataobj)
dx, dy, dz = (float(v) for v in img.header.get_zooms())
if L.shape != ct.shape or not np.allclose(lab.affine, img.affine, atol=1e-3):
    raise SystemExit("image and label are on different grids")


def ts(stem):
    m = canon(f"{ts_dir}/{stem}.nii.gz")
    if m.shape != ct.shape or not np.allclose(m.affine, img.affine, atol=1e-2):
        raise SystemExit(f"program mask {stem} is on a different grid than the image")
    return np.asanyarray(m.dataobj) > 0


colon, hip, sacrum, bladder = ts("colon"), ts("hip_left") | ts("hip_right"), ts("sacrum"), ts("urinary_bladder")
fem = ts("femur_left") | ts("femur_right")
for name, m in (("colon", colon), ("hip", hip), ("sacrum", sacrum)):
    if not m.any():
        raise SystemExit(f"program found no {name}")

z_bottom = int(np.where(hip.any((0, 1)))[0].min())
step = max(int(round(2.0 / dx)), 1)
grow = ndimage.generate_binary_structure(2, 2)
z_top = None
for k in range(z_bottom, ct.shape[2]):
    sa, hi = sacrum[::step, ::step, k], hip[::step, ::step, k]
    if sa.any() and hi.any() and (ndimage.binary_dilation(sa, grow, iterations=2) & hi).any():
        z_top = k
        break
if z_top is None:
    raise SystemExit("sacroiliac joint not found")
cut = colon.copy()
cut[:, :, :z_bottom] = False
cut[:, :, z_top + 1:] = False
if not cut.any():
    raise SystemExit("no colon between the landmarks")
labels, n = ndimage.label(cut)
zs = np.where(cut.any((0, 1)))[0]
low = np.argwhere(cut[:, :, zs.min()])[0]
rect_p = labels == labels[low[0], low[1], zs.min()]


def dice(a, b):
    s = a.sum() + b.sum()
    return float(2 * (a & b).sum() / s) if s else float("nan")


ml = dx * dy * dz / 1000
E = {"rectum": L == 13, "bladder": L == 14, "colon": L == 10}
if not E["rectum"].any():
    raise SystemExit("doctor's rectum label is empty in this case")
ext = lambda m: np.where(m.any((0, 1)))[0]
ez, pz = ext(E["rectum"]), ext(rect_p)
stats = {
    "case": case, "rule": RULE,
    "rectum": {"dice": round(dice(E["rectum"], rect_p), 3), "doctor_ml": round(float(E["rectum"].sum() * ml), 1),
               "program_ml": round(float(rect_p.sum() * ml), 1),
               "doctor_length_mm": round(float((ez.max() - ez.min() + 1) * dz), 1),
               "program_length_mm": round(float((pz.max() - pz.min() + 1) * dz), 1),
               "doctor_bottom_minus_program_bottom_mm": round(float((ez.min() - pz.min()) * dz), 1),
               "doctor_top_minus_program_top_mm": round(float((ez.max() - pz.max()) * dz), 1)},
    "bladder": {"dice": round(dice(E["bladder"], bladder), 3), "doctor_ml": round(float(E["bladder"].sum() * ml), 1),
                "program_ml": round(float(bladder.sum() * ml), 1)},
    "colon_plus_rectum": {"dice": round(dice(E["colon"] | E["rectum"], colon), 3)},
    "femoral_heads_doctor_inside_program_femur": round(float(((L == 15) | (L == 16))[fem].sum()
                                                             / max(((L == 15) | (L == 16)).sum(), 1)), 3),
    "grid": {"shape": list(ct.shape), "spacing_mm": [round(dx, 3), round(dy, 3), round(dz, 3)]},
}
print(json.dumps(stats))

# ---- figure: axial through rectum centre, axial through bladder centre, sagittal and coronal through the rectum
COL = {"rectum": "#FF7F0E", "bladder": "#1F77FF"}
P = {"rectum": rect_p, "bladder": bladder}
win = lambda a: np.clip((a + 160) / 400, 0, 1)
cen = np.round(np.argwhere(E["rectum"]).mean(0)).astype(int)
bz = int(np.round(np.argwhere(E["bladder"])[:, 2].mean())) if E["bladder"].any() else cen[2]
half = int(round(110 / dx))
x0, x1 = max(cen[0] - half, 0), min(cen[0] + half, ct.shape[0])
y0, y1 = max(cen[1] - half, 0), min(cen[1] + half, ct.shape[1])
za, zb = max(z_bottom - int(30 / dz), 0), min(max(z_top, ez.max()) + int(60 / dz), ct.shape[2])
ax_view = lambda a, z: a[x0:x1, y0:y1, z].T[::-1]            # anterior up
sag_view = lambda a: a[cen[0], y0:y1, za:zb].T[::-1]          # head up
cor_view = lambda a: a[x0:x1, cen[1], za:zb].T[::-1]
views = [("Axial, middle of the doctor's rectum", lambda a: ax_view(a, cen[2]), 1, False),
         ("Axial, middle of the bladder", lambda a: ax_view(a, bz), 1, False),
         ("Side view through the rectum", sag_view, dz / dy, True),
         ("Front view through the rectum", cor_view, dz / dx, True)]
fig, axs = plt.subplots(1, 4, figsize=(22, 6.5))
for ax, (title, f, aspect, lines) in zip(axs, views):
    ax.imshow(win(f(ct)), cmap="gray", aspect=aspect)
    for k in COL:
        e, p = f(E[k]), f(P[k])
        if e.any():
            ax.contour(e, [0.5], colors=COL[k], linewidths=1.8)
        if p.any():
            ax.contour(p, [0.5], colors=COL[k], linewidths=1.3, linestyles="dashed")
    if lines:
        for z in (z_bottom, z_top):
            ax.axhline(zb - 1 - z, color="white", lw=0.8, ls=":")
    ax.set_title(title, fontsize=11)
    ax.axis("off")
r = stats["rectum"]
fig.suptitle(f"WORD {case}: doctor solid, program (TotalSegmentator 2.18.0) dashed.   rectum Dice {r['dice']:.2f}, "
             f"length doctor {r['doctor_length_mm']:.0f} mm, program {r['program_length_mm']:.0f} mm.   "
             f"bladder Dice {stats['bladder']['dice']:.2f}", fontsize=12)
fig.text(0.5, 0.02, "Orange rectum, blue bladder. Program rectum = its colon mask between the lower edge of the hip "
         "bones and the lower edge of the sacroiliac joints (white dotted lines); the doctor's contour is not used "
         "to build it.", ha="center", fontsize=10, color="#555555")
fig.savefig(out_png, dpi=110, bbox_inches="tight")
Path(out_png).with_suffix(".json").write_text(json.dumps(stats, indent=1))
print(out_png)
