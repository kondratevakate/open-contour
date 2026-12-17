"""Evaluate several open models' prostate masks against the clinical contour and the implanted metal
(method open-models-v1). Rules fixed on 2026-11-27 before any result of the new models was seen.

Models and the label used as "prostate":
  totalsegmentator  TotalSegmentator 2.18.0 task total, prostate.nii.gz (main run, CPU)
  cads              CADS task 556 research weights, label 7 (seminal vesicle = label 8, reported separately)
  vista3d           VISTA3D bundle, class prompt 118, voxels == 118 (255 = not processed, ignored)
  voxtell           VoxTell v1.1, text prompt "prostate", mask > 0 (trained on this dataset: contaminated control)
Every mask is mapped to the DICOM grid of the CT through its own affine (nearest voxel), as in
prostate_clinical_style_v1.py, so all models are compared on the same voxels.

Per patient and model: Dice, HD95 (mm), volume (ml) of the mask and of the clinical "Prostate".
Metal: CT voxels of 2000 HU or more inside the search region of prostate-markers-v1 (clinical contour
grown by 7 mm, or TotalSegmentator prostate grown by 7 mm; the same region for every model).
  v1 (voxels): share of metal voxels inside each contour (as in prostate-markers-v1).
  v2 (objects, proposed 2026-11-26, pending Kate's approval): connected components (26-connectivity);
     an object is inside a contour when its centroid voxel is; signed distance from the centroid to the
     contour surface in mm (negative inside); "inside with 2 mm tolerance" = distance <= 2 mm.
     Patients with more than 6 objects are flagged as seed patients.
Output: <DATA>/projects/open-contour/edgecases-open-models-v1/<pid>.json (one per patient, all models) and
summary.json (medians with 95% bootstrap CI over patients, 2000 resamples, seed 0). Nothing earlier is touched.

Usage (venv with nibabel, pydicom, scipy, matplotlib): OC_DATA_ROOT=/mnt/c/Projects/data python -I eval_open_models_v1.py [pid ...]
       a list of patients writes per-patient files only; "--summary" alone rebuilds summary.json from them.
"""
import io
import json
import os
import sys
import time
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pydicom
from matplotlib.path import Path as MPath
from scipy import ndimage

DATA = Path(os.environ["OC_DATA_ROOT"]) if os.environ.get("OC_DATA_ROOT") else None  # set explicitly, e.g. /mnt/c/Projects/data
if DATA is None:
    raise SystemExit("set OC_DATA_ROOT to the root of the data tree (laptop: /mnt/c/Projects/data)")
DL = DATA / "datasets/imaging/prostate-anatomical-edge-cases/version-unverified/downloads"
OC = DATA / "projects/open-contour"
OUT = OC / "edgecases-open-models-v1"
HU_MIN = 2000.0
MARGIN_MM = 7.0
TOL_MM = 2.0
SEED_OBJECTS = 6
# Public clinical prostate far smaller than the authors' Supplementary Table 2 (found by the briefing session
# on 2026-11-27; the public RTSTRUCT itself differs, not a rasterization bug). Reported with and without them.
TABLE_MISMATCH = {"Prostate-AEC-036", "Prostate-AEC-118", "Prostate-AEC-046", "Prostate-AEC-014", "Prostate-AEC-129"}
MODELS = {  # name -> (path pattern, labels counted as prostate, labels for seminal vesicle or None)
    "totalsegmentator": (OC / "edgecases-ts2.18.0-full/{pid}/ts/prostate.nii.gz", None, None),
    "cads": (OC / "edgecases-open-models-v1-masks/cads/{pid}/{pid}_part_556.nii.gz", [7], [8]),
    "vista3d": (OC / "edgecases-open-models-v1-masks/vista/{pid}/{pid}_trans.nii.gz", [118], None),
    "voxtell": (OC / "edgecases-open-models-v1-masks/voxtell/{pid}_prostate.nii.gz", None, None),
}


def read_zip(path):
    with zipfile.ZipFile(path) as z:
        return [pydicom.dcmread(io.BytesIO(z.read(n))) for n in z.namelist() if n.endswith(".dcm")]


def load_ct_and_clinical(pid):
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
    ct = np.stack([f.pixel_array * float(getattr(f, "RescaleSlope", 1)) + float(getattr(f, "RescaleIntercept", 0))
                   for f in files]).astype(np.float32)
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
    grid = dict(zs=zs, x0=x0, y0=y0, dr=dr, dc=dc, shape=(nz, nr, nc), spacing=(dz, dr, dc))
    return ct, E, grid


def on_grid(path, labels, g):
    """Mask from a NIfTI (labels: list of values, or None for > 0) on the DICOM grid, nearest voxel."""
    img = nib.load(path)
    data = np.asanyarray(img.dataobj)
    m = np.isin(np.rint(data), labels) if labels else data > 0  # binary masks (TotalSegmentator, VoxTell)
    shape, inv = np.array(img.shape[:3]), np.linalg.inv(img.affine)
    nz, nr, nc = g["shape"]
    cc, rr = np.meshgrid(np.arange(nc), np.arange(nr))
    lx, ly = -(g["x0"] + cc.ravel() * g["dc"]), -(g["y0"] + rr.ravel() * g["dr"])  # DICOM LPS -> RAS
    T = np.zeros((nz, nr, nc), bool)
    for k in range(nz):
        ras = np.c_[lx, ly, np.full(lx.size, g["zs"][k]), np.ones(lx.size)]
        ijk = np.rint((inv @ ras.T)[:3].T).astype(np.int32)
        ok = np.all((ijk >= 0) & (ijk < shape), 1)
        flat = np.zeros(lx.size, bool)
        flat[ok] = m[ijk[ok, 0], ijk[ok, 1], ijk[ok, 2]]
        T[k] = flat.reshape(nr, nc)
    return T


def dice(a, b):
    s = a.sum() + b.sum()
    return float(2 * (a & b).sum() / s) if s else None


def hd95(a, b, sp):
    if not a.any() or not b.any():
        return None
    sa, sb = a & ~ndimage.binary_erosion(a), b & ~ndimage.binary_erosion(b)
    da = ndimage.distance_transform_edt(~sb, sampling=sp)[sa]
    db = ndimage.distance_transform_edt(~sa, sampling=sp)[sb]
    return float(np.percentile(np.concatenate([da, db]), 95))


def signed_dist(mask, sp):
    """Signed distance to the mask surface in mm, negative inside."""
    if not mask.any():
        return None
    return ndimage.distance_transform_edt(~mask, sampling=sp) - ndimage.distance_transform_edt(mask, sampling=sp)


def one_case(pid):
    ct, E, g = load_ct_and_clinical(pid)
    if not E.any():
        return {"patient": pid, "skipped": "clinical prostate contour empty"}
    masks, sv, missing = {}, {}, []
    for name, (pat, lab, svlab) in MODELS.items():
        f = Path(str(pat).format(pid=pid))
        if not f.exists():
            missing.append(name)
            continue
        masks[name] = on_grid(f, lab, g)
        if svlab:
            sv[name] = on_grid(f, svlab, g)
    # crop around everything, padded by the margin plus 10 mm
    allm = E.copy()
    for m in masks.values():
        allm |= m
    sp = g["spacing"]
    idx = np.argwhere(allm)
    pad = np.ceil((MARGIN_MM + 10.0) / np.array(sp)).astype(int) + 1
    lo, hi = np.maximum(idx.min(0) - pad, 0), np.minimum(idx.max(0) + pad + 1, E.shape)
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    ct, e = ct[sl], E[sl]
    masks = {k: v[sl] for k, v in masks.items()}
    sv = {k: v[sl] for k, v in sv.items()}
    ml = float(np.prod(sp)) / 1000
    # search region of prostate-markers-v1: clinical + 7 mm, or TotalSegmentator + 7 mm
    region = ndimage.distance_transform_edt(~e, sampling=sp) <= MARGIN_MM
    if "totalsegmentator" in masks and masks["totalsegmentator"].any():
        region |= ndimage.distance_transform_edt(~masks["totalsegmentator"], sampling=sp) <= MARGIN_MM
    metal = (ct >= HU_MIN) & region
    lab, nobj = ndimage.label(metal, structure=np.ones((3, 3, 3)))
    cents = [tuple(int(round(v)) for v in c) for c in ndimage.center_of_mass(metal, lab, range(1, nobj + 1))] if nobj else []
    res = {"patient": pid, "spacing_mm_zrc": [round(v, 3) for v in sp], "clinical_ml": round(float(e.sum() * ml), 1),
           "metal_voxels": int(metal.sum()), "metal_objects": nobj, "seed_patient": nobj > SEED_OBJECTS,
           "public_contour_disagrees_with_table": pid in TABLE_MISMATCH, "missing_models": missing, "models": {}}
    contours = {"clinical": e, **masks}
    for name, m in contours.items():
        r = {"ml": round(float(m.sum() * ml), 1)}
        if name != "clinical":
            r.update(dice=dice(e, m), hd95_mm=hd95(e, m, sp))
            if name in sv:
                both = m | sv[name]
                r.update(sv_ml=round(float(sv[name].sum() * ml), 1), dice_prostate_plus_sv=dice(e, both),
                         hd95_prostate_plus_sv_mm=hd95(e, both, sp))
        if metal.any():
            r["v1_metal_voxel_share"] = float((metal & m).sum() / metal.sum())
            sd = signed_dist(m, sp)
            d = [float(sd[c]) if sd is not None else None for c in cents]
            r["v2_object_inside"] = [bool(m[c]) for c in cents]
            r["v2_object_signed_dist_mm"] = [round(x, 2) if x is not None else None for x in d]
            r["v2_share_inside"] = float(np.mean(r["v2_object_inside"]))
            r["v2_share_inside_tol2mm"] = float(np.mean([x is not None and x <= TOL_MM for x in d]))
        res["models"][name] = r
    return res


def boot_ci(v, rng):
    v = np.asarray(v, float)
    b = np.median(rng.choice(v, size=(2000, v.size), replace=True), axis=1)
    return {"n": int(v.size), "median": float(np.median(v)), "ci_lo": float(np.percentile(b, 2.5)),
            "ci_hi": float(np.percentile(b, 97.5)), "q1": float(np.percentile(v, 25)), "q3": float(np.percentile(v, 75))}


def summarize():
    rows = [json.loads(f.read_text()) for f in sorted(OUT.glob("Prostate-AEC-*.json"))]
    all_used = [r for r in rows if "skipped" not in r]
    res = {"all": summarize_set(all_used, rows),
           "without_table_mismatch": summarize_set([r for r in all_used if r["patient"] not in TABLE_MISMATCH], rows)}
    (OUT / "summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1)[:5000])


def summarize_set(used, rows):
    rng = np.random.default_rng(0)
    out = {"method": "open-models-v1", "n_patients": len(used),
           "skipped": [r["patient"] for r in rows if "skipped" in r], "models": {}}
    names = sorted({k for r in used for k in r["models"]} - {"clinical"})
    for name in names:
        have = [r for r in used if name in r["models"]]
        o = {"n": len(have)}
        for key in ("dice", "hd95_mm", "dice_prostate_plus_sv"):
            v = [r["models"][name][key] for r in have if r["models"][name].get(key) is not None]
            if v:
                o[key] = boot_ci(v, rng)
        o["volume_ratio_model_over_clinical"] = boot_ci(
            [r["models"][name]["ml"] / r["clinical_ml"] for r in have if r["clinical_ml"] > 0], rng)
        o["smaller_than_clinical"] = int(sum(r["models"][name]["ml"] < r["clinical_ml"] for r in have))
        met = [r for r in have if r["metal_objects"] >= 2 and not r["seed_patient"]]
        for key in ("v1_metal_voxel_share", "v2_share_inside", "v2_share_inside_tol2mm"):
            m_ = [r["models"][name][key] for r in met]
            c_ = [r["models"]["clinical"][key] for r in met]
            if m_:
                o[key] = {"model": boot_ci(m_, rng), "clinical": boot_ci(c_, rng),
                          "paired_clinical_minus_model": boot_ci(np.array(c_) - np.array(m_), rng),
                          "pooled_objects_model": float(np.mean([x for r in met for x in r["models"][name].get("v2_object_inside", [])])) if key == "v2_share_inside" else None,
                          "n_marker_patients_excluding_seeds": len(met)}
        out["models"][name] = o
    return out


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    args = sys.argv[1:]
    if args == ["--summary"]:
        summarize()
        sys.exit(0)
    pids = args or sorted(p.parent.parent.name for p in (OC / "edgecases-ts2.18.0-full").glob("Prostate-AEC-*/ts/prostate.nii.gz"))
    fails, t0 = [], time.time()
    for i, pid in enumerate(pids, 1):
        try:
            r = one_case(pid)
            (OUT / f"{pid}.json").write_text(json.dumps(r, indent=1))
            note = r.get("skipped") or " ".join(f"{k} {v.get('dice', 0) or 0:.2f}" for k, v in r["models"].items() if k != "clinical")
        except Exception as ex:  # listed, run continues
            fails.append(pid)
            note = f"FAILED: {ex}"
        print(f"[{i}/{len(pids)}] {pid} ETA {(time.time() - t0) / i * (len(pids) - i) / 60:.0f} min {note}", flush=True)
    if not args:
        summarize()
    print("finished; failed:", fails or "none", flush=True)
    sys.exit(1 if fails else 0)
