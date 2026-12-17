"""Prostate: model contour turned into a clinical-style contour, then compared with the clinical one.

Method prostate-clinical-style-v1. Rules fixed on 2026-11-26, before any result was seen:
  raw            model prostate as is (same as metrics v2, repeated here as the baseline);
  levels         model prostate kept only on the slices where the clinical "Prostate" is drawn;
  margin7        model prostate grown by 7.0 mm in all directions (same margin as dose-pilot-v1);
  margin7_levels margin7, then kept only on the clinical slices.
"levels" and "margin7_levels" borrow the clinical slice range, so they are upper bounds, like the rectum
rule "docslices". "margin7" uses nothing from the clinical contour.
For each rule: Dice, HD95 (mm), volume. Patients with an empty clinical prostate are skipped and listed.
Output: one json per patient and summary.json (medians with a 95% bootstrap CI over patients, 2000
resamples, seed 0) in a new folder; earlier results are not touched.

Usage (WSL venv with nibabel, pydicom, scipy): python -I prostate_clinical_style_v1.py [pid ...]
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
OUT = DATA / "projects/open-contour/edgecases-ts2.18.0-full-prostate-clinical-style-v1"
MARGIN_MM = 7.0
RULES = ("raw", "levels", "margin7", "margin7_levels")
OUT.mkdir(parents=True, exist_ok=True)


def read_zip(path):
    with zipfile.ZipFile(path) as z:
        return [pydicom.dcmread(io.BytesIO(z.read(n))) for n in z.namelist() if n.endswith(".dcm")]


def dice(a, b):
    s = a.sum() + b.sum()
    return float(2 * (a & b).sum() / s) if s else None


def hd95(a, b, spacing):
    """Symmetric 95th-percentile surface distance in mm (as in case_metrics_v2.py)."""
    if not a.any() or not b.any():
        return None
    sa = a & ~ndimage.binary_erosion(a)
    sb = b & ~ndimage.binary_erosion(b)
    da = ndimage.distance_transform_edt(~sb, sampling=spacing)[sa]
    db = ndimage.distance_transform_edt(~sa, sampling=spacing)[sb]
    return float(np.percentile(np.concatenate([da, db]), 95))


def one_case(pid, keep=None):
    """Metrics for one patient. If keep is a dict, the cropped masks and CT (HU) are stored in it for QC."""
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
    E = np.zeros((nz, nr, nc), bool)
    for rc in rs.ROIContourSequence:
        if names[rc.ReferencedROINumber] != "Prostate":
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
            E[k, r0:r1, c0:c1] ^= inside
    if not E.any():
        return {"patient": pid, "skipped": "clinical prostate contour empty"}

    img = nib.load(RUN / pid / "ts" / "prostate.nii.gz")
    data = np.asanyarray(img.dataobj) > 0
    shape, inv = np.array(img.shape), np.linalg.inv(img.affine)
    cc, rr = np.meshgrid(np.arange(nc), np.arange(nr))
    lx, ly = -(x0 + cc.ravel() * dc), -(y0 + rr.ravel() * dr)
    T = np.zeros((nz, nr, nc), bool)
    for k in range(nz):
        ras = np.c_[lx, ly, np.full(lx.size, zs[k]), np.ones(lx.size)]
        ijk = np.rint((inv @ ras.T)[:3].T).astype(np.int32)
        ok = np.all((ijk >= 0) & (ijk < shape), 1)
        flat = np.zeros(lx.size, bool)
        flat[ok] = data[ijk[ok, 0], ijk[ok, 1], ijk[ok, 2]]
        T[k] = flat.reshape(nr, nc)
    if not T.any():
        return {"patient": pid, "skipped": "model prostate empty"}

    # Work on a crop around both masks, padded by the margin plus 10 mm, so the grown mask is not clipped.
    idx = np.argwhere(E | T)
    pad = np.ceil((MARGIN_MM + 10.0) / np.array(spacing)).astype(int) + 1
    lo = np.maximum(idx.min(0) - pad, 0)
    hi = np.minimum(idx.max(0) + pad + 1, E.shape)
    sl = tuple(slice(l, h) for l, h in zip(lo, hi))
    e, t = E[sl], T[sl]
    grown = ndimage.distance_transform_edt(~t, sampling=spacing) <= MARGIN_MM
    on = e.any((1, 2))  # slices of the crop where the clinical prostate is drawn
    cand = {"raw": t, "levels": t & on[:, None, None], "margin7": grown, "margin7_levels": grown & on[:, None, None]}
    ml = dr * dc * dz / 1000
    res = {"patient": pid, "spacing_mm_zrc": [round(v, 3) for v in spacing], "margin_mm": MARGIN_MM,
           "clinical_ml": round(float(e.sum() * ml), 1), "clinical_slices": int(on.sum())}
    for rule in RULES:
        m = cand[rule]
        res[rule] = {"dice": dice(e, m), "hd95_mm": hd95(e, m, spacing), "model_ml": round(float(m.sum() * ml), 1)}
    if keep is not None:
        ct = np.stack([f.pixel_array[sl[1], sl[2]] * float(getattr(f, "RescaleSlope", 1)) + float(getattr(f, "RescaleIntercept", 0))
                       for f in files[sl[0]]]).astype(np.float32)
        keep.update(ct=ct, clinical=e, model=t, grown=grown, spacing=spacing)
    return res


def summarize():
    rng = np.random.default_rng(0)
    rows = [json.loads(f.read_text()) for f in sorted(OUT.glob("Prostate-AEC-*.json"))]
    used = [r for r in rows if "skipped" not in r]
    out = {"method": "prostate-clinical-style-v1", "margin_mm": MARGIN_MM, "n_used": len(used),
           "skipped": [{"patient": r["patient"], "why": r["skipped"]} for r in rows if "skipped" in r], "rules": {}}
    for rule in RULES:
        o = {}
        for key in ("dice", "hd95_mm"):
            v = np.array([r[rule][key] for r in used if r[rule][key] is not None])
            boot = np.median(rng.choice(v, size=(2000, v.size), replace=True), axis=1)
            o[key] = {"n": int(v.size), "median": float(np.median(v)), "ci_lo": float(np.percentile(boot, 2.5)),
                      "ci_hi": float(np.percentile(boot, 97.5)), "q1": float(np.percentile(v, 25)),
                      "q3": float(np.percentile(v, 75))}
        ratio = np.array([r["clinical_ml"] / r[rule]["model_ml"] for r in used if r[rule]["model_ml"] > 0])
        o["clinical_over_model_volume_median"] = float(np.median(ratio))
        out["rules"][rule] = o
    (OUT / "summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    pids = sys.argv[1:] or sorted(p.parent.parent.name for p in RUN.glob("Prostate-AEC-*/ts/prostate.nii.gz"))
    todo = [p for p in pids if sys.argv[1:] or not (OUT / f"{p}.json").exists()]
    print(f"{len(pids) - len(todo)} done earlier, {len(todo)} to run; output {OUT}", flush=True)
    fails, t0 = [], time.time()
    for i, pid in enumerate(todo, 1):
        t = time.time()
        try:
            r = one_case(pid)
            (OUT / f"{pid}.json").write_text(json.dumps(r, indent=1))
            note = r.get("skipped") or " ".join(f"{k} {r[k]['dice']:.3f}" for k in RULES)
        except Exception as e:  # counted, reported, run continues
            fails.append(pid)
            note = f"FAILED: {e}"
        eta = (time.time() - t0) / i * (len(todo) - i) / 60
        print(f"[{i}/{len(todo)}] {pid} {time.time() - t:.0f}s failures={len(fails)} ETA {eta:.0f} min  {note}", flush=True)
    if not sys.argv[1:]:
        summarize()
    print(f"finished: {len(todo)} run, {len(fails)} failed: {fails or 'none'}", flush=True)
    sys.exit(1 if fails else 0)
