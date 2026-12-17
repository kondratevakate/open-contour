"""Example panel for Figure 1 of the AIinRT 2027 abstract: clinical vs model contours on one patient.

Case choice is a fixed rule, not a visual pick: the patient whose clinical/model prostate volume ratio is
closest to the cohort median (metrics v2, all cases present at run time); ties broken by prostate Dice closest to the median.
With 78 cases (2026-11-18) this was Prostate-AEC-064; with 112 cases (2026-11-20) Prostate-AEC-048; with all 123 complete cases (2026-11-21) it is Prostate-AEC-042 (ratio 1.98, Dice 0.65).
Clinical contours: RTSTRUCT "Prostate" and "Rectum". Model: TotalSegmentator 2.18.0 prostate, and its
colon kept within the height of the model's own prostate (rule prostate-v1, as in pilot/case_metrics_v2.py).
Output: example_panel.png (axial through the prostate centre, sagittal through the prostate centre).
No patient identifiers are drawn. Run in the WSL venv: python -I make_example_panel.py
"""
import io
import json
import statistics as st
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pydicom
from matplotlib.lines import Line2D
from matplotlib.path import Path as MPath
from scipy import ndimage

DATA = Path("/mnt/c/Projects/data")
DL = DATA / "datasets/imaging/prostate-anatomical-edge-cases/version-unverified/downloads"
RUN = DATA / "projects/open-contour/edgecases-ts2.18.0-full"
V2 = DATA / "projects/open-contour/edgecases-ts2.18.0-full-metrics-v2"
OUT = Path(__file__).resolve().parent
CLIN, MODEL = "#E07B00", "#1F5FBF"

# ---- case by rule
M = {p.stem: json.loads(p.read_text()) for p in sorted(V2.glob("Prostate-AEC-*.json"))}
# the example needs both clinical structures: skip public cases with an empty prostate or rectum contour
M = {c: m for c, m in M.items() if m["prostate"]["clinical_ml"] > 0 and "rectum_docslices" in m}
ratio = {c: m["prostate"]["clinical_ml"] / m["prostate"]["model_ml"] for c, m in M.items()}
med_r = st.median(ratio.values())
med_d = st.median(m["prostate"]["dice"] for m in M.values())
pid = min(M, key=lambda c: (round(abs(ratio[c] - med_r), 4), abs(M[c]["prostate"]["dice"] - med_d)))
print(json.dumps({"case": pid, "n": len(M), "ratio": round(ratio[pid], 3), "median_ratio": round(med_r, 3),
                  "dice": round(M[pid]["prostate"]["dice"], 3)}))


def read_zip(path):
    with zipfile.ZipFile(path) as z:
        return [pydicom.dcmread(io.BytesIO(z.read(n))) for n in z.namelist() if n.endswith(".dcm")]


files = [d for d in read_zip(DL / f"{pid}_CT.zip") if hasattr(d, "ImagePositionPatient")]
files.sort(key=lambda d: float(d.ImagePositionPatient[2]))
if not np.allclose(np.array(files[0].ImageOrientationPatient, float), [1, 0, 0, 0, 1, 0], atol=1e-3):
    raise SystemExit("rotated series")
zs = np.array([float(d.ImagePositionPatient[2]) for d in files])
x0, y0 = float(files[0].ImagePositionPatient[0]), float(files[0].ImagePositionPatient[1])
dr, dc = (float(v) for v in files[0].PixelSpacing)
dz = float(np.median(np.diff(zs)))
ct = np.stack([(d.pixel_array * float(getattr(d, "RescaleSlope", 1))
                + float(getattr(d, "RescaleIntercept", 0))).astype(np.float32) for d in files])
nz, nr, nc = ct.shape

rs = read_zip(DL / f"{pid}_RTSTRUCT.zip")[0]
names = {r.ROINumber: r.ROIName for r in rs.StructureSetROISequence}


def clinical(name):
    m = np.zeros(ct.shape, bool)
    for rc in rs.ROIContourSequence:
        if names[rc.ReferencedROINumber] != name:
            continue
        for c in getattr(rc, "ContourSequence", []):
            p = np.array(c.ContourData, float).reshape(-1, 3)
            k = int(np.argmin(np.abs(zs - p[0, 2])))
            if abs(zs[k] - p[0, 2]) > dz / 2:
                continue
            poly = np.c_[(p[:, 0] - x0) / dc, (p[:, 1] - y0) / dr]
            c0, r0 = np.floor(poly.min(0)).astype(int).clip(0)
            c1, r1 = min(int(np.ceil(poly[:, 0].max())) + 1, nc), min(int(np.ceil(poly[:, 1].max())) + 1, nr)
            gc, gr = np.meshgrid(np.arange(c0, c1), np.arange(r0, r1))
            m[k, r0:r1, c0:c1] ^= MPath(poly).contains_points(np.c_[gc.ravel(), gr.ravel()]).reshape(gr.shape)
    if not m.any():
        raise SystemExit(f"clinical ROI {name!r} missing or empty")
    return m


E = {"prostate": clinical("Prostate"), "rectum": clinical("Rectum")}

stems = {"prostate": "prostate", "colon": "colon"}
imgs = {k: nib.load(RUN / pid / "ts" / f"{s}.nii.gz") for k, s in stems.items()}
inv = np.linalg.inv(imgs["colon"].affine)
data = {k: np.asanyarray(v.dataobj) > 0 for k, v in imgs.items()}
shape = np.array(imgs["colon"].shape)
cc, rr = np.meshgrid(np.arange(nc), np.arange(nr))
lx, ly = -(x0 + cc.ravel() * dc), -(y0 + rr.ravel() * dr)
T = {k: np.zeros(ct.shape, bool) for k in stems}
for k in range(nz):
    ijk = np.rint((inv @ np.c_[lx, ly, np.full(lx.size, zs[k]), np.ones(lx.size)].T)[:3].T).astype(np.int32)
    ok = np.all((ijk >= 0) & (ijk < shape), 1)
    for s in stems:
        flat = np.zeros(lx.size, bool)
        flat[ok] = data[s][ijk[ok, 0], ijk[ok, 1], ijk[ok, 2]]
        T[s][k] = flat.reshape(nr, nc)
# model rectum, rule prostate-v1 (identical to case_metrics_v2.py)
pzr = np.where(T["prostate"].any((1, 2)))[0]
cut = T["colon"].copy()
cut[:pzr.min()] = False
cut[pzr.max() + 1:] = False
lab, _ = ndimage.label(cut)
T["rectum"] = lab == lab[tuple(np.argwhere(cut)[0])] if cut.any() else np.zeros_like(cut)

# ---- views through the centre of the clinical prostate
pz = int(np.round(np.where(E["prostate"].any((1, 2)))[0].mean()))
prow, pcol = (int(np.round(v)) for v in np.argwhere(E["prostate"][pz]).mean(0))
half = int(round(60 / dr))  # 12 cm field
r0, r1, c0, c1 = max(prow - half, 0), min(prow + half, nr), max(pcol - half, 0), min(pcol + half, nc)
zh = int(round(60 / dz))
z0, z1 = max(pz - zh, 0), min(pz + zh, nz)
win = lambda a: np.clip((a - (40 - 200)) / 400, 0, 1)
views = [("axial", ct[pz, r0:r1, c0:c1], {k: (E[k][pz, r0:r1, c0:c1], T[k][pz, r0:r1, c0:c1]) for k in E}, 1.0),
         ("sagittal", ct[z0:z1, r0:r1, pcol][::-1],
          {k: (E[k][z0:z1, r0:r1, pcol][::-1], T[k][z0:z1, r0:r1, pcol][::-1]) for k in E}, dz / dr)]

fig, axs = plt.subplots(1, 2, figsize=(2.4, 1.95), gridspec_kw={"wspace": 0.04})
for ax, (title, img, ms, aspect) in zip(axs, views):
    ax.imshow(win(img), cmap="gray", aspect=aspect, interpolation="bilinear")
    for e, t in ms.values():
        if e.any():
            ax.contour(e, [0.5], colors=CLIN, linewidths=0.9)
        if t.any():
            ax.contour(t, [0.5], colors=MODEL, linewidths=0.9)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.text(0.03, 0.97, title, transform=ax.transAxes, color="white", fontsize=6, va="top")
axs[0].set_title("a  One patient", loc="left", fontweight="bold", fontsize=6.5)
axs[1].legend(handles=[Line2D([], [], color=CLIN, lw=1.2, label="clinical"),
                       Line2D([], [], color=MODEL, lw=1.2, label="model")],
              loc="lower right", fontsize=5.5, frameon=True, framealpha=0.85, borderpad=0.2, handlelength=1.2)
fig.savefig(OUT / "example_panel.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
print(OUT / "example_panel.png")
