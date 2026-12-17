"""QC sheet for one Edge-Cases case: expert RTSTRUCT contours vs TotalSegmentator 2.18.0 (task total).

Usage: python -I qc_case.py <case_label> <ct_dir> <rtstruct_dir> <ts_dir> <out_png>

Rectum from TotalSegmentator is its colon mask cut to the cranio-caudal extent of the expert rectum.
This cut is provisional for the pilot only (it borrows the expert's extent); the study rule is fixed in D2.
No patient identifiers are read into the figure or printed.
TotalSegmentator masks are resampled slice by slice (nearest neighbour) onto the DICOM grid, so a
1024 x 1024 x 180 series fits in a few GB of RAM.
"""
import glob
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pydicom
from matplotlib.path import Path as MPath

case_label, ct_dir, rs_dir, ts_dir, out_png = sys.argv[1:6]

# ---- CT volume on the DICOM grid (z, row, col), LPS millimetres
files = [pydicom.dcmread(f) for f in glob.glob(f"{ct_dir}/**/*.dcm", recursive=True)]
files = [d for d in files if hasattr(d, "ImagePositionPatient")]
files.sort(key=lambda d: float(d.ImagePositionPatient[2]))
iop = np.array(files[0].ImageOrientationPatient, float)
if not np.allclose(iop, [1, 0, 0, 0, 1, 0], atol=1e-3):
    raise SystemExit(f"non-axial or rotated series, IOP={iop.tolist()}; QC script assumes identity orientation")
zs = np.array([float(d.ImagePositionPatient[2]) for d in files])
x0, y0 = float(files[0].ImagePositionPatient[0]), float(files[0].ImagePositionPatient[1])
dr, dc = (float(v) for v in files[0].PixelSpacing)  # row spacing (y), column spacing (x)
ct = np.stack([(d.pixel_array * float(getattr(d, "RescaleSlope", 1))
                + float(getattr(d, "RescaleIntercept", 0))).astype(np.float32) for d in files])
nz, nr, nc = ct.shape
steps = np.diff(zs)
dz = float(np.median(steps))
if np.ptp(steps) > 0.01 * dz:
    raise SystemExit(f"uneven slice spacing {steps.min():.3f}-{steps.max():.3f} mm; volumes would be wrong")

# ---- expert masks from RTSTRUCT polygons
rs = pydicom.dcmread(glob.glob(f"{rs_dir}/**/*.dcm", recursive=True)[0])
names = {r.ROINumber: r.ROIName for r in rs.StructureSetROISequence}
cc, rr = np.meshgrid(np.arange(nc), np.arange(nr))
pix = np.c_[cc.ravel(), rr.ravel()]


def expert_mask(name):
    m = np.zeros(ct.shape, bool)
    found = False
    for rc in rs.ROIContourSequence:
        if names[rc.ReferencedROINumber] != name:
            continue
        found = True
        for c in getattr(rc, "ContourSequence", []):
            p = np.array(c.ContourData, float).reshape(-1, 3)
            k = int(np.argmin(np.abs(zs - p[0, 2])))
            if abs(zs[k] - p[0, 2]) > dz / 2:
                continue
            poly = np.c_[(p[:, 0] - x0) / dc, (p[:, 1] - y0) / dr]
            inside = MPath(poly).contains_points(pix).reshape(nr, nc)
            m[k] ^= inside  # XOR handles holes drawn as separate contours
    if not found or not m.any():
        raise SystemExit(f"expert ROI {name!r} missing or empty")
    return m


# ---- TotalSegmentator masks resampled (nearest) onto the DICOM grid, one slice at a time
slice_lps = np.c_[x0 + cc.ravel() * dc, y0 + rr.ravel() * dr]


def ts_mask(stem):
    img = nib.load(f"{ts_dir}/{stem}.nii.gz")
    inv = np.linalg.inv(img.affine)
    data = np.asanyarray(img.dataobj) > 0
    shape = np.array(data.shape)
    out = np.zeros(ct.shape, bool)
    for k in range(nz):
        ras = np.c_[-slice_lps[:, 0], -slice_lps[:, 1], np.full(len(slice_lps), zs[k]), np.ones(len(slice_lps))]
        ijk = np.rint((inv @ ras.T)[:3].T).astype(np.int32)
        ok = np.all((ijk >= 0) & (ijk < shape), 1)
        flat = np.zeros(len(ijk), bool)
        flat[ok] = data[ijk[ok, 0], ijk[ok, 1], ijk[ok, 2]]
        out[k] = flat.reshape(nr, nc)
    return out


def dice(a, b):
    s = a.sum() + b.sum()
    return float(2 * (a & b).sum() / s) if s else float("nan")


E = {"prostate": expert_mask("Prostate"), "bladder": expert_mask("Bladder"), "rectum": expert_mask("Rectum")}
colon = ts_mask("colon")
ez = np.where(E["rectum"].any((1, 2)))[0]
rect_cut = colon.copy()
rect_cut[: ez.min()] = False
rect_cut[ez.max() + 1:] = False
T = {"prostate": ts_mask("prostate"), "bladder": ts_mask("urinary_bladder"), "rectum": rect_cut}
D = {k: dice(E[k], T[k]) for k in E}
vol = lambda m: float(m.sum() * dr * dc * dz / 1000)
stats = {k: {"dice": round(D[k], 3), "expert_ml": round(vol(E[k]), 1), "ts_ml": round(vol(T[k]), 1)} for k in E}
stats["colon_uncut_vs_expert_rectum_dice"] = round(dice(colon, E["rectum"]), 3)
stats["grid"] = {"shape_zrc": [nz, nr, nc], "spacing_mm_zrc": [round(dz, 3), round(dr, 3), round(dc, 3)]}
print(json.dumps(stats))

# ---- figure
COL = {"prostate": "#00A651", "bladder": "#0072BD", "rectum": "#D95F02"}
win = lambda a: np.clip((a - (40 - 200)) / 400, 0, 1)
cz = lambda m: int(np.round(np.mean(np.where(m.any((1, 2)))[0])))
pz = cz(E["prostate"])
prow, pcol = (int(np.round(v)) for v in np.argwhere(E["prostate"][pz]).mean(0))
# crop the in-plane view to the pelvis around the prostate (display only; analysis uses the full field)
half = int(round(90 / dr))
r0, r1 = max(prow - half, 0), min(prow + half, nr)
c0, c1 = max(pcol - half, 0), min(pcol + half, nc)
ax_sl = lambda a, z: a[z, r0:r1, c0:c1]
views = [("Axial, prostate centre", ax_sl(ct, pz), {k: (ax_sl(E[k], pz), ax_sl(T[k], pz)) for k in E}, 1)]
for lab, key in (("bladder", "bladder"), ("rectum", "rectum")):
    z = cz(E[key])
    views.append((f"Axial, {lab} centre", ax_sl(ct, z), {k: (ax_sl(E[k], z), ax_sl(T[k], z)) for k in E}, 1))
views += [("Sagittal through prostate", ct[:, r0:r1, pcol][::-1],
           {k: (E[k][:, r0:r1, pcol][::-1], T[k][:, r0:r1, pcol][::-1]) for k in E}, dz / dr),
          ("Coronal through prostate", ct[:, prow, c0:c1][::-1],
           {k: (E[k][:, prow, c0:c1][::-1], T[k][:, prow, c0:c1][::-1]) for k in E}, dz / dc)]

fig, axs = plt.subplots(1, 5, figsize=(24, 6))
for ax, (title, img, ms, aspect) in zip(axs, views):
    ax.imshow(win(img), cmap="gray", aspect=aspect)
    for k, (e, t) in ms.items():
        if e.any():
            ax.contour(e, [0.5], colors=COL[k], linewidths=1.6)
        if t.any():
            ax.contour(t, [0.5], colors=COL[k], linewidths=1.2, linestyles="dashed")
    ax.set_title(title, fontsize=11)
    ax.axis("off")
fig.suptitle(f"Pilot {case_label} (Prostate-Anatomical-Edge-Cases): expert contour solid, TotalSegmentator 2.18.0 dashed.   "
             + "   ".join(f"{k} Dice {D[k]:.2f}" for k in E), fontsize=12)
fig.text(0.5, 0.02, "Green prostate, blue bladder, orange rectum. Program rectum = its colon mask cut to the height of the "
         "expert rectum (pilot only). Soft-tissue window, level 40, width 400 HU. Views cropped to 18 cm around the prostate.",
         ha="center", fontsize=10, color="#555555")
fig.savefig(out_png, dpi=110, bbox_inches="tight")
Path(out_png).with_suffix(".json").write_text(json.dumps(stats, indent=1))
print(out_png)
