"""Metrics v2 for the Edge-Cases run: one pass, one cohort, surface distance added.

For every patient that has TotalSegmentator output and kept DICOM zips, compute against the clinical
contours:
  prostate, bladder: Dice, HD95 (mm), volumes;
  rectum, rule "docslices": model colon kept within the slices of the clinical rectum (as in qc_case.py);
  rectum, rule "prostate-v1": model colon kept within the height of the model's own prostate, then the
  piece connected to the lowest colon voxel (as in qc_rectum_rule.py);
  for each rectum rule: Dice, HD95, volume and length.
HD95 = 95th percentile of the symmetric surface distances, computed in mm on a crop around both masks.
Version 1 results (metrics.json next to each case) are kept unchanged; this writes a new folder.

Usage: python -I case_metrics_v2.py            (all finished cases; resumable, skips existing json)
       python -I case_metrics_v2.py <pid> ...  (selected cases, recomputed)
"""
import io
import json
import sys
import time
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pydicom
from matplotlib.path import Path as MPath
from scipy import ndimage

DATA = Path("/mnt/c/Projects/data")
DL = DATA / "datasets/imaging/prostate-anatomical-edge-cases/version-unverified/downloads"
RUN = DATA / "projects/open-contour/edgecases-ts2.18.0-full"
OUT = DATA / "projects/open-contour/edgecases-ts2.18.0-full-metrics-v2"
OUT.mkdir(parents=True, exist_ok=True)


def read_zip(path):
    with zipfile.ZipFile(path) as z:
        return [pydicom.dcmread(io.BytesIO(z.read(n))) for n in z.namelist() if n.endswith(".dcm")]


def dice(a, b):
    s = a.sum() + b.sum()
    return float(2 * (a & b).sum() / s) if s else None


def hd95(a, b, spacing):
    """Symmetric 95th-percentile surface distance in mm; None if either mask is empty."""
    if not a.any() or not b.any():
        return None
    idx = np.argwhere(a | b)
    pad = np.ceil(10.0 / np.array(spacing)).astype(int) + 1
    lo = np.maximum(idx.min(0) - pad, 0)
    hi = np.minimum(idx.max(0) + pad + 1, a.shape)
    sl = tuple(slice(l, h) for l, h in zip(lo, hi))
    a, b = a[sl], b[sl]
    sa = a & ~ndimage.binary_erosion(a)
    sb = b & ~ndimage.binary_erosion(b)
    da = ndimage.distance_transform_edt(~sb, sampling=spacing)[sa]
    db = ndimage.distance_transform_edt(~sa, sampling=spacing)[sb]
    return float(np.percentile(np.concatenate([da, db]), 95))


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
    spacing = (dz, dr, dc)

    rs = read_zip(DL / f"{pid}_RTSTRUCT.zip")[0]
    names = {r.ROINumber: r.ROIName for r in rs.StructureSetROISequence}

    def expert(name):
        m = np.zeros((nz, nr, nc), bool)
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
                c1, r1 = np.ceil(poly.max(0)).astype(int) + 1
                c1, r1 = min(c1, nc), min(r1, nr)
                gc, gr = np.meshgrid(np.arange(c0, c1), np.arange(r0, r1))
                inside = MPath(poly).contains_points(np.c_[gc.ravel(), gr.ravel()]).reshape(gr.shape)
                m[k, r0:r1, c0:c1] ^= inside  # XOR handles holes drawn as separate contours (as qc_case.py)
        return m

    E = {k: expert(n) for k, n in (("prostate", "Prostate"), ("bladder", "Bladder"), ("rectum", "Rectum"))}

    stems = {"prostate": "prostate", "bladder": "urinary_bladder", "colon": "colon"}
    imgs = {k: nib.load(RUN / pid / "ts" / f"{s}.nii.gz") for k, s in stems.items()}
    aff = imgs["colon"].affine
    data = {k: np.asanyarray(v.dataobj) > 0 for k, v in imgs.items()}
    shape = np.array(imgs["colon"].shape)
    inv = np.linalg.inv(aff)
    cc, rr = np.meshgrid(np.arange(nc), np.arange(nr))
    lx, ly = -(x0 + cc.ravel() * dc), -(y0 + rr.ravel() * dr)
    T = {k: np.zeros((nz, nr, nc), bool) for k in stems}
    for k in range(nz):
        ras = np.c_[lx, ly, np.full(lx.size, zs[k]), np.ones(lx.size)]
        ijk = np.rint((inv @ ras.T)[:3].T).astype(np.int32)
        ok = np.all((ijk >= 0) & (ijk < shape), 1)
        for s in stems:
            flat = np.zeros(lx.size, bool)
            flat[ok] = data[s][ijk[ok, 0], ijk[ok, 1], ijk[ok, 2]]
            T[s][k] = flat.reshape(nr, nc)

    ml = dr * dc * dz / 1000
    length = lambda m: float((np.ptp(np.where(m.any((1, 2)))[0]) + 1) * dz) if m.any() else 0.0
    res = {"patient": pid, "spacing_mm_zrc": [round(v, 3) for v in spacing]}
    for k in ("prostate", "bladder"):
        res[k] = {"dice": dice(E[k], T[k]), "hd95_mm": hd95(E[k], T[k], spacing),
                  "clinical_ml": round(float(E[k].sum() * ml), 1), "model_ml": round(float(T[k].sum() * ml), 1)}
    if E["rectum"].any():
        ez = np.where(E["rectum"].any((1, 2)))[0]
        doc = T["colon"].copy()
        doc[:ez.min()] = False
        doc[ez.max() + 1:] = False
        own = np.zeros_like(T["colon"])
        if T["prostate"].any():
            pz = np.where(T["prostate"].any((1, 2)))[0]
            cut = T["colon"].copy()
            cut[:pz.min()] = False
            cut[pz.max() + 1:] = False
            if cut.any():
                lab, _ = ndimage.label(cut)
                low = np.argwhere(cut)[0]
                own = lab == lab[tuple(low)]
        res["rectum_clinical_ml"] = round(float(E["rectum"].sum() * ml), 1)
        res["rectum_clinical_length_mm"] = length(E["rectum"])
        for rule, m in (("rectum_docslices", doc), ("rectum_prostate_v1", own)):
            res[rule] = {"dice": dice(E["rectum"], m), "hd95_mm": hd95(E["rectum"], m, spacing),
                         "model_ml": round(float(m.sum() * ml), 1), "model_length_mm": length(m)}
    else:
        res["rectum_note"] = "no clinical rectum contour"
    return res


pids = sys.argv[1:] or sorted(p.parent.name for p in RUN.glob("Prostate-AEC-*/metrics.json"))
todo = [p for p in pids if sys.argv[1:] or not (OUT / f"{p}.json").exists()]
print(f"{len(pids) - len(todo)} done earlier, {len(todo)} to run; output {OUT}", flush=True)
fails, t0 = [], time.time()
for i, pid in enumerate(todo, 1):
    t = time.time()
    try:
        r = one_case(pid)
        (OUT / f"{pid}.json").write_text(json.dumps(r, indent=1))
        pd_, ph_ = r["prostate"]["dice"], r["prostate"]["hd95_mm"]  # None when the clinical prostate is empty
        note = "prostate: clinical contour empty" if ph_ is None else f"prostate dice {pd_:.3f} hd95 {ph_:.1f}"
    except Exception as e:  # counted, reported, run continues
        fails.append(pid)
        note = f"FAILED: {e}"
    eta = (time.time() - t0) / i * (len(todo) - i) / 60
    print(f"[{i}/{len(todo)}] {pid} {time.time() - t:.0f}s failures={len(fails)} ETA {eta:.0f} min  {note}", flush=True)
sys.exit(1 if fails and len(fails) == len(todo) else 0)
