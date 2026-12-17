"""QC of a rectum rule that does not use the expert contour (rule "bone-v1").

Program rectum = TotalSegmentator colon mask kept between two bone landmarks found by the program itself:
  bottom: lowest slice of the hip bones (inferior edge of the ischial tuberosities; RTOG "Rectum", GU definition,
          Gay et al. 2012, doi:10.1016/j.ijrobp.2012.01.023);
  top:    lowest slice where sacrum and hip bone lie within about 4 mm of each other (inferior edge of the
          sacroiliac joints; one of the trial definitions quoted in the discussion of Gay et al. 2012);
then only the piece connected to the lowest colon voxel is kept (drops sigmoid loops that dip into the pelvis).

Exploratory: this is a proposal for the PI's visual verdict, not the frozen study rule. Old results are not touched.
Reads DICOM straight from the kept zips; nothing is extracted. No patient identifiers are printed or drawn.

Rule "prostate-v1": colon mask kept within the height of the program's own prostate mask (the clinical rectum in
this dataset is drawn along the target only, median length 48 mm), then the piece connected to the lowest voxel.

Usage: python -I qc_rectum_rule.py <bone-v1|prostate-v1> <out_dir> <pid> [<pid> ...]
The rule has no default: it must be named on the command line.
"""
import io
import json
import sys
import time
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pydicom
from matplotlib.path import Path as MPath
from scipy import ndimage

RULES = {
    "bone-v1": (["colon", "hip_left", "hip_right", "sacrum"],
                "lower edge of the sitting bones (bottom) and lower edge of the sacroiliac joints (top)",
                "colon between the landmarks"),
    "prostate-v1": (["colon", "prostate"],
                    "bottom and top of the program's own prostate",
                    "colon within the height of its own prostate"),
}
if len(sys.argv) < 4 or sys.argv[1] not in RULES:
    raise SystemExit(__doc__)
RULE = sys.argv[1]
STEMS, LINES_TEXT, MASK_TEXT = RULES[RULE]
DATA = Path("/mnt/c/Projects/data")
DL = DATA / "datasets/imaging/prostate-anatomical-edge-cases/version-unverified/downloads"
RUN = DATA / "projects/open-contour/edgecases-ts2.18.0-full"
out_dir = Path(sys.argv[2])
pids = sys.argv[3:]
out_dir.mkdir(parents=True, exist_ok=True)


def read_zip(path):
    with zipfile.ZipFile(path) as z:
        return [pydicom.dcmread(io.BytesIO(z.read(n))) for n in z.namelist() if n.endswith(".dcm")]


def dice(a, b):
    s = a.sum() + b.sum()
    return float(2 * (a & b).sum() / s) if s else float("nan")


def one_case(pid):
    files = [d for d in read_zip(DL / f"{pid}_CT.zip") if hasattr(d, "ImagePositionPatient")]
    files.sort(key=lambda d: float(d.ImagePositionPatient[2]))
    iop = np.array(files[0].ImageOrientationPatient, float)
    if not np.allclose(iop, [1, 0, 0, 0, 1, 0], atol=1e-3):
        raise RuntimeError(f"rotated series, IOP={iop.tolist()}")
    zs = np.array([float(d.ImagePositionPatient[2]) for d in files])
    x0, y0 = float(files[0].ImagePositionPatient[0]), float(files[0].ImagePositionPatient[1])
    dr, dc = (float(v) for v in files[0].PixelSpacing)
    dz = float(np.median(np.diff(zs)))
    if np.ptp(np.diff(zs)) > 0.01 * dz:
        raise RuntimeError("uneven slice spacing")
    nz, nr, nc = len(files), files[0].Rows, files[0].Columns

    # expert rectum from RTSTRUCT polygons (rasterised inside each polygon's bounding box only)
    rs = read_zip(DL / f"{pid}_RTSTRUCT.zip")[0]
    names = {r.ROINumber: r.ROIName for r in rs.StructureSetROISequence}
    expert = np.zeros((nz, nr, nc), bool)
    for rc in rs.ROIContourSequence:
        if names[rc.ReferencedROINumber] != "Rectum":
            continue
        for c in getattr(rc, "ContourSequence", []):
            p = np.array(c.ContourData, float).reshape(-1, 3)
            k = int(np.argmin(np.abs(zs - p[0, 2])))
            if abs(zs[k] - p[0, 2]) > dz / 2:
                continue
            poly = np.c_[(p[:, 0] - x0) / dc, (p[:, 1] - y0) / dr]
            c0, r0 = np.floor(poly.min(0)).astype(int).clip(0)
            c1, r1 = np.ceil(poly.max(0)).astype(int) + 1
            c1, r1 = min(c1, nc), min(r1, nr)
            gc, gr = np.meshgrid(np.arange(c0, c1), np.arange(r0, r1))
            inside = MPath(poly).contains_points(np.c_[gc.ravel(), gr.ravel()]).reshape(gr.shape)
            expert[k, r0:r1, c0:c1] ^= inside
    if not expert.any():
        raise RuntimeError("expert ROI 'Rectum' missing or empty")

    # program masks on the DICOM grid (nearest neighbour), one index computation per slice for all masks
    stems = STEMS
    imgs = {s: nib.load(RUN / pid / "ts" / f"{s}.nii.gz") for s in stems}
    aff = imgs["colon"].affine
    for s in stems:
        if not np.allclose(imgs[s].affine, aff) or imgs[s].shape != imgs["colon"].shape:
            raise RuntimeError(f"program masks on different grids ({s})")
    data = {s: np.asanyarray(imgs[s].dataobj) > 0 for s in stems}
    shape = np.array(imgs["colon"].shape)
    inv = np.linalg.inv(aff)
    cc, rr = np.meshgrid(np.arange(nc), np.arange(nr))
    lx, ly = -(x0 + cc.ravel() * dc), -(y0 + rr.ravel() * dr)  # LPS to RAS
    T = {s: np.zeros((nz, nr, nc), bool) for s in stems}
    for k in range(nz):
        ras = np.c_[lx, ly, np.full(lx.size, zs[k]), np.ones(lx.size)]
        ijk = np.rint((inv @ ras.T)[:3].T).astype(np.int32)
        ok = np.all((ijk >= 0) & (ijk < shape), 1)
        for s in stems:
            flat = np.zeros(lx.size, bool)
            flat[ok] = data[s][ijk[ok, 0], ijk[ok, 1], ijk[ok, 2]]
            T[s][k] = flat.reshape(nr, nc)
    for s in stems:
        if not T[s].any():
            raise RuntimeError(f"program found no {s}")

    # landmarks (slice index grows towards the head)
    if RULE == "bone-v1":
        hip = T["hip_left"] | T["hip_right"]
        z_bottom = int(np.where(hip.any((1, 2)))[0].min())
        step = max(int(round(2.0 / dr)), 1)  # work at about 2 mm in plane
        grow = ndimage.generate_binary_structure(2, 2)
        z_top = None
        for k in range(z_bottom, nz):
            sa, hi = T["sacrum"][k, ::step, ::step], hip[k, ::step, ::step]
            if sa.any() and hi.any() and (ndimage.binary_dilation(sa, grow, iterations=2) & hi).any():
                z_top = k
                break
        if z_top is None:
            raise RuntimeError("sacroiliac joint not found (sacrum and hip never adjacent)")
    else:  # prostate-v1
        pz = np.where(T["prostate"].any((1, 2)))[0]
        z_bottom, z_top = int(pz.min()), int(pz.max())

    cut = T["colon"].copy()
    cut[:z_bottom] = False
    cut[z_top + 1:] = False
    if not cut.any():
        raise RuntimeError("no colon between the two landmarks")
    lab, n = ndimage.label(cut)
    lowest = np.argwhere(cut)[0]  # first voxel in z order = most inferior
    new = lab == lab[tuple(lowest)]

    ez = np.where(expert.any((1, 2)))[0]
    old = T["colon"].copy()
    old[: ez.min()] = False
    old[ez.max() + 1:] = False
    ml = dr * dc * dz / 1000
    res = {
        "patient": pid, "rule": RULE,
        "dice_new": round(dice(expert, new), 3), "dice_old_expert_extent": round(dice(expert, old), 3),
        "expert_ml": round(float(expert.sum() * ml), 1), "program_ml": round(float(new.sum() * ml), 1),
        "expert_bottom_minus_landmark_mm": round(float((ez.min() - z_bottom) * dz), 1),
        "expert_top_minus_landmark_mm": round(float((ez.max() - z_top) * dz), 1),
        "expert_length_mm": round(float((ez.max() - ez.min() + 1) * dz), 1),
        "program_length_mm": round(float((z_top - z_bottom + 1) * dz), 1),
        "pieces_between_landmarks": int(n),
    }

    # sagittal panel through the middle column of the expert rectum
    col = int(np.round(np.argwhere(expert)[:, 2].mean()))
    rows = np.where((expert | new)[:, :, col].any(0))[0]
    rmid = int(rows.mean())
    half = int(round(100 / dr))
    r0, r1 = max(rmid - half, 0), min(rmid + half, nr)
    za, zb = max(z_bottom - int(40 / dz), 0), min(max(z_top, ez.max()) + int(60 / dz), nz)
    ct = np.stack([(files[k].pixel_array[r0:r1, col] * float(getattr(files[k], "RescaleSlope", 1))
                    + float(getattr(files[k], "RescaleIntercept", 0))) for k in range(za, zb)]).astype(np.float32)
    panel = {"ct": ct[::-1], "expert": expert[za:zb, r0:r1, col][::-1], "new": new[za:zb, r0:r1, col][::-1],
             "aspect": dz / dr, "y_bottom": zb - 1 - z_bottom, "y_top": zb - 1 - z_top}
    return res, panel


results, panels, failures = [], [], []
t0 = time.time()
for i, pid in enumerate(pids, 1):
    t = time.time()
    try:
        res, panel = one_case(pid)
        results.append(res)
        panels.append((res, panel))
        note = f"dice new {res['dice_new']} old {res['dice_old_expert_extent']}"
    except Exception as e:  # reported, counted, and written to the results file
        failures.append({"patient": pid, "error": str(e)})
        note = f"FAILED: {e}"
    eta = (time.time() - t0) / i * (len(pids) - i) / 60
    print(f"[{i}/{len(pids)}] {pid} {time.time() - t:.0f}s failures={len(failures)} ETA {eta:.1f} min  {note}", flush=True)
    (out_dir / "results.json").write_text(json.dumps({"rule": RULE, "results": results, "failures": failures}, indent=1))

if panels:
    ncol = min(4, len(panels))
    nrow = int(np.ceil(len(panels) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 5.2 * nrow), squeeze=False)
    for ax in axs.ravel():
        ax.axis("off")
    for ax, (res, p) in zip(axs.ravel(), panels):
        ax.imshow(np.clip((p["ct"] + 160) / 400, 0, 1), cmap="gray", aspect=p["aspect"])
        ax.contour(p["expert"], [0.5], colors="#FF7F0E", linewidths=1.8)
        if p["new"].any():
            ax.contour(p["new"], [0.5], colors="#00E5FF", linewidths=1.4, linestyles="dashed")
        for y in (p["y_bottom"], p["y_top"]):
            ax.axhline(y, color="white", lw=0.8, ls=":")
        ax.set_title(f"{res['patient'].replace('Prostate-', '')}   Dice {res['dice_new']:.2f} "
                     f"(with the doctor's height: {res['dice_old_expert_extent']:.2f})\n"
                     f"length: doctor {res['expert_length_mm']:.0f} mm, program {res['program_length_mm']:.0f} mm",
                     fontsize=10)
    fig.suptitle(f"Rectum rule {RULE}, side view. Orange solid: doctor's rectum. Blue dashed: program "
                 f"(TotalSegmentator 2.18.0 {MASK_TEXT}).\nWhite dotted lines: {LINES_TEXT}.", fontsize=12)
    fig.savefig(out_dir / "qc_rectum_rule_sheet.png", dpi=110, bbox_inches="tight")
    print(out_dir / "qc_rectum_rule_sheet.png")
sys.exit(1 if failures and not results else 0)
