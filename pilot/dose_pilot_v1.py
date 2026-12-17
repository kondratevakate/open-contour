"""Dose pilot (method dose-pilot-v1): does replacing the clinical contour with the model contour change
the dose numbers a planner would read?

One plan per patient, optimized on the CLINICAL contours with the open planning toolkit pyRadPlan
(Python port of matRad, version pinned below). The same dose distribution is then evaluated on
  - the clinical rectum and bladder, and
  - the model (TotalSegmentator 2.18.0) rectum and bladder,
so any difference comes from the contour only (recalculation, protocol step D2; no re-planning yet).
Target coverage of the model prostate gland under the clinical plan is reported as a side number.

Plan (fixed, not tuned per patient): photons, 7 equispaced coplanar beams (IMRT), bixel 7 mm,
SVD pencil beam, dose grid 5 mm, 60 Gy in 20 fractions (dose convention "total"); target = clinical
"Prostate" structure as delivered in the dataset, grown by 7 mm for planning (dose is normalized and
reported on the structure itself); objectives: target squared deviation 60 Gy (priority 1000), rectum and bladder squared overdosing
above 50 Gy (priorities 30 and 20), femoral heads above 30 Gy (priority 10). A first run with strong
rectum sparing (priority 300 above 40 Gy) underdosed the target next to the rectum (D98 at 37% of the
mean) and was discarded. The plan is then scaled so that 95% of the target gets 60 Gy (D95 = 60 Gy);
the factor is written to the output. This is a research plan, not a clinical one.

Model rectum: model colon within the slices of the clinical rectum ("docslices", an upper bound,
it borrows the clinical extent) and within the height of the model's own prostate ("prostate-v1"),
as in case_metrics_v2.py.

Inputs: Edge-Cases CT and RTSTRUCT zips; TotalSegmentator output of the main run.
Output: <DATA>/projects/open-contour/dose-pilot-v1/<pid>/ dose_metrics.json, dvh.csv, qc.png.
Run in the pyRadPlan venv (WSL): python -I dose_pilot_v1.py Prostate-AEC-001
"""
import io
import json
import shutil
import sys
import tempfile
import time
import zipfile
from importlib.metadata import version
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pydicom
import SimpleITK as sitk

PYRADPLAN_VERSION = "0.9.0"
if version("pyRadPlan") != PYRADPLAN_VERSION:
    raise SystemExit(f"pyRadPlan {version('pyRadPlan')} installed, this method is fixed to {PYRADPLAN_VERSION}")

from pyRadPlan import PhotonPlan, calc_dose_influence, fluence_optimization, generate_stf, load_patient  # noqa: E402
from pyRadPlan.cst import create_voi  # noqa: E402
from scipy import ndimage  # noqa: E402
from pyRadPlan.optimization.objectives import SquaredDeviation, SquaredOverdosing  # noqa: E402

DATA = Path("/mnt/c/Projects/data")
DL = DATA / "datasets/imaging/prostate-anatomical-edge-cases/version-unverified/downloads"
RUN = DATA / "projects/open-contour/edgecases-ts2.18.0-full"
OUT = DATA / "projects/open-contour/dose-pilot-v1"
RX = 60.0
FRACTIONS = 20
GANTRY = [0, 51, 103, 154, 206, 257, 308]
PLAIN = {"clinical_rectum": "rectum, doctor", "model_rectum_docslices": "rectum, program (doctor's slices)",
         "model_rectum_prostate_v1": "rectum, program (own rule)", "clinical_bladder": "bladder, doctor",
         "model_bladder": "bladder, program", "clinical_prostate": "prostate, doctor (target)"}
MARGIN_MM = 7.0
BODY_HU = -300.0  # body contour of the v2 methods: voxels above this, holes filled per slice, largest component
NEAR_MM = 30.0


def add_body(ct, cst):
    """Add the patient outline to the structure set as an EXTERNAL structure without objectives.

    Why (found 2026-11-29, audit finding F1): pyRadPlan 0.9.0 computes dose only in voxels that belong to
    some structure (dose/engines/_base.py, _init_voxel_selection). The public RTSTRUCTs hold the prostate,
    rectum, bladder and femoral heads only, so without an outline every other voxel is exactly 0 Gy.
    A BODY structure delivered with the dataset is used as it is. Returns (mask, source)."""
    for v in cst.vois:
        if v.name.lower() in ("body", "external", "skin"):
            return sitk.GetArrayFromImage(v.mask).astype(bool), f"dataset structure {v.name}"
    m = sitk.GetArrayFromImage(ct.cube_hu) > BODY_HU
    for k in range(m.shape[0]):
        m[k] = ndimage.binary_fill_holes(m[k])
    lab, n = ndimage.label(m)
    if n == 0:
        raise SystemExit("body contour is empty")
    m = lab == (np.bincount(lab.ravel())[1:].argmax() + 1)
    del lab
    ref = cst.vois[0]
    img = sitk.GetImageFromArray(m.astype(np.uint8))
    img.CopyInformation(ref.mask)
    cst.vois.append(create_voi({"name": "BODY", "grid": ref.grid, "voi_type": "EXTERNAL", "mask": img}))
    return m, f"CT above {BODY_HU:.0f} HU, holes filled per slice, largest component"


def zero_dose_share(dose, body, target, spacing):
    """Share of body voxels within NEAR_MM of the target whose dose is exactly 0 Gy. A computed dose is
    never exactly zero that close to the target, so anything above a trace means dose was not computed there."""
    idx = np.argwhere(target)
    pad = np.ceil(NEAR_MM / np.array(spacing)).astype(int) + 1
    lo, hi = np.maximum(idx.min(0) - pad, 0), np.minimum(idx.max(0) + pad + 1, target.shape)
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    near = (ndimage.distance_transform_edt(~target[sl], sampling=spacing) <= NEAR_MM) & body[sl]
    return float((dose[sl][near] == 0).mean())


def dvh_points(dose, mask, ml_per_voxel):
    """Dose points of one structure. Absolute volumes (cm3 above a dose) are the primary rectum measure:
    the percentage above a dose depends on how long the structure is drawn, the absolute volume near the
    target does not (protocol, assumptions block of 2026-11-20)."""
    d = dose[mask]
    if d.size == 0:
        return None
    v = lambda x: float((d >= x).mean() * 100)
    return {"mean_gy": float(d.mean()), "max_gy": float(d.max()), "d98_gy": float(np.percentile(d, 2)),
            "d95_gy": float(np.percentile(d, 5)), "d2_gy": float(np.percentile(d, 98)),
            "v40_pct": v(40), "v50_pct": v(50), "v57_pct": v(57), "v60_pct": v(60),
            **{f"v{x}_cm3": float((d >= x).sum() * ml_per_voxel) for x in (40, 50, 57, 60)},
            "ml": round(float(d.size * ml_per_voxel), 1)}


def model_masks(pid, zs, x0, y0, dr, dc, shape):
    """TotalSegmentator masks on the CT grid, (nz, nr, nc) with z ascending, as in case_metrics_v2.py."""
    nz, nr, nc = shape
    stems = {"prostate": "prostate", "bladder": "urinary_bladder", "colon": "colon"}
    imgs = {k: nib.load(RUN / pid / "ts" / f"{s}.nii.gz") for k, s in stems.items()}
    inv = np.linalg.inv(imgs["colon"].affine)
    data = {k: np.asanyarray(v.dataobj) > 0 for k, v in imgs.items()}
    dims = np.array(imgs["colon"].shape)
    cc, rr = np.meshgrid(np.arange(nc), np.arange(nr))
    lx, ly = -(x0 + cc.ravel() * dc), -(y0 + rr.ravel() * dr)
    T = {k: np.zeros(shape, bool) for k in stems}
    for k in range(nz):
        ijk = np.rint((inv @ np.c_[lx, ly, np.full(lx.size, zs[k]), np.ones(lx.size)].T)[:3].T).astype(np.int32)
        ok = np.all((ijk >= 0) & (ijk < dims), 1)
        for s in stems:
            flat = np.zeros(lx.size, bool)
            flat[ok] = data[s][ijk[ok, 0], ijk[ok, 1], ijk[ok, 2]]
            T[s][k] = flat.reshape(nr, nc)
    return T


def main(pid, *, body, out_root, method):
    """body, out_root and method have no defaults on purpose: dose-pilot-v1 is body=False, the v2 method
    (dose_pilot_v2.py) is body=True in its own folder."""
    t0 = time.time()
    out = out_root / pid
    out.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="dose-pilot-"))
    try:
        for mod in ("CT", "RTSTRUCT"):
            # pyRadPlan wants one flat folder, and both zips name their files 1-1.dcm: without a prefix
            # the RTSTRUCT overwrites a CT slice (found 2026-11-20, the plan came out distorted)
            (work / "dicom").mkdir(exist_ok=True)
            with zipfile.ZipFile(DL / f"{pid}_{mod}.zip") as z:
                for n in z.namelist():
                    if n.endswith(".dcm"):
                        (work / "dicom" / f"{mod}_{Path(n).name}").write_bytes(z.read(n))
        ct, cst = load_patient(work / "dicom")
        files = sorted((pydicom.dcmread(io.BytesIO(p.read_bytes()), stop_before_pixels=True)
                        for p in (work / "dicom").rglob("*.dcm")), key=lambda d: getattr(d, "Modality", ""))
        cts = sorted((d for d in files if d.Modality == "CT"), key=lambda d: float(d.ImagePositionPatient[2]))
    finally:
        shutil.rmtree(work, ignore_errors=True)

    zs = np.array([float(d.ImagePositionPatient[2]) for d in cts])
    x0, y0 = float(cts[0].ImagePositionPatient[0]), float(cts[0].ImagePositionPatient[1])
    dr, dc = (float(v) for v in cts[0].PixelSpacing)
    dz = float(np.median(np.diff(zs)))
    if np.ptp(np.diff(zs)) > 0.01 * dz:
        raise SystemExit(f"{pid}: uneven CT slice spacing {sorted(set(np.round(np.diff(zs), 2)))}; a slice is missing")
    shape = (len(cts), cts[0].Rows, cts[0].Columns)

    types = {"prostate": "TARGET", "rectum": "OAR", "bladder": "OAR", "femur_head_l": "OAR", "femur_head_r": "OAR"}
    names = [v.name.lower() for v in cst.vois]
    # prostate, rectum and bladder are required; a femoral head is only a planning constraint and some
    # public cases lack one (Prostate-AEC-010 and -012 have no right femoral head, found 2026-11-24)
    for name in ("prostate", "rectum", "bladder"):
        if name not in names:
            raise SystemExit(f"{pid}: structure {name} missing; found {names}")
    missing_femurs = [f for f in ("femur_head_l", "femur_head_r") if f not in names]
    if missing_femurs:
        print(f"{pid}: no {missing_femurs} contour; planned without that constraint", flush=True)
    # The DICOM importer types VOIs from their names; the VOI class is fixed by its type, so the clinical
    # "Prostate" is rebuilt as a Target with the same mask instead of changing the field.
    for i, v in enumerate(cst.vois):
        t = types.get(v.name.lower())
        if v.name.lower() == "prostate":
            # planning target = clinical "Prostate" grown by MARGIN_MM in 3D, as a clinic adds a margin
            # for set-up; without it the beam edge falls inside the structure (first runs, 2026-11-20).
            m = sitk.GetArrayFromImage(v.mask).astype(bool)
            clin_prostate = m.copy()
            idx = np.argwhere(m)
            pad = np.ceil(MARGIN_MM / np.array([dz, dr, dc])).astype(int) + 1
            lo, hi = np.maximum(idx.min(0) - pad, 0), np.minimum(idx.max(0) + pad + 1, m.shape)
            sl = tuple(slice(a_, b_) for a_, b_ in zip(lo, hi))
            grown = np.zeros_like(m)
            grown[sl] = ndimage.distance_transform_edt(~m[sl], sampling=(dz, dr, dc)) <= MARGIN_MM
            img = sitk.GetImageFromArray(grown.astype(np.uint8))
            img.CopyInformation(v.mask)
            cst.vois[i] = create_voi({**v.model_dump(exclude={"voi_type", "mask"}), "voi_type": "TARGET", "mask": img})
        elif t and v.voi_type != t:
            cst.vois[i] = create_voi({**v.model_dump(exclude={"voi_type"}), "voi_type": t, "mask": v.mask})
    vois = {v.name.lower(): v for v in cst.vois}
    if vois["prostate"].voi_type != "TARGET":
        raise SystemExit("clinical prostate could not be set as the target")
    vois["prostate"].objectives = [SquaredDeviation(priority=1000, d_ref=RX, quantity="physical_dose")]
    vois["rectum"].objectives = [SquaredOverdosing(priority=30, d_max=50.0, quantity="physical_dose")]
    vois["bladder"].objectives = [SquaredOverdosing(priority=20, d_max=50.0, quantity="physical_dose")]
    for f in ("femur_head_l", "femur_head_r"):
        if f in vois:
            vois[f].objectives = [SquaredOverdosing(priority=10, d_max=30.0, quantity="physical_dose")]

    body_mask, body_source = add_body(ct, cst) if body else (None, None)

    pln = PhotonPlan(radiation_mode="photons", machine="Generic", num_of_fractions=FRACTIONS,
                     prescribed_dose=RX, dose_convention="total")
    pln.prop_stf = {"generator": "photonIMRT", "gantry_angles": GANTRY, "couch_angles": [0] * len(GANTRY),
                    "bixel_width": 7}
    pln.prop_dose_calc = {"engine": "SVDPB", "dose_grid": {"resolution": {"x": 5.0, "y": 5.0, "z": 5.0}}}
    pln.prop_opt = {"problem": "nonlin_fluence", "solver": "scipy"}

    stf = generate_stf(ct, cst, pln)
    dij = calc_dose_influence(ct, cst, stf, pln)
    w = fluence_optimization(ct, cst, stf, dij, pln)
    dose = sitk.GetArrayFromImage(dij.compute_result_ct_grid(w)["physical_dose"]).astype(np.float64)

    clin = {k: sitk.GetArrayFromImage(vois[k].mask).astype(bool) for k in ("rectum", "bladder")}
    clin["prostate"] = clin_prostate
    ptv = sitk.GetArrayFromImage(vois["prostate"].mask).astype(bool)
    if dose.shape != shape or clin["bladder"].shape != shape:
        raise SystemExit(f"grid mismatch: dose {dose.shape}, mask {clin['bladder'].shape}, CT {shape}")
    raw_d95 = float(np.percentile(dose[clin["prostate"]], 5))
    raw_mean = float(dose[clin["prostate"]].mean())
    scale = RX / raw_d95
    dose *= scale
    # plan sanity before any contour comparison: a usable plan is roughly homogeneous in the target
    homogeneity = float(np.percentile(dose[clin["prostate"]], 98) / np.percentile(dose[clin["prostate"]], 2))
    zero_share = None
    if body:
        zero_share = zero_dose_share(dose, body_mask, ptv, (dz, dr, dc))
        if zero_share > 0.01:
            raise SystemExit(f"{pid}: {zero_share:.1%} of body voxels within {NEAR_MM:.0f} mm of the target are exactly 0 Gy; dose was not computed there")

    # keep the dose and the clinical masks so plan problems can be inspected without planning again
    np.savez_compressed(out / "dose_and_clinical_masks.npz", dose=dose.astype(np.float32), zs=zs,
                        **{f"clin_{k}": v for k, v in clin.items()})
    tz = np.where(clin["prostate"].any((1, 2)))[0]
    per_slice = [(int(k), round(float(zs[k]), 1), int(clin["prostate"][k].sum()),
                  round(float(dose[k][clin["prostate"][k]].mean()), 1)) for k in tz]
    print("target dose per slice (index, z mm, voxels, mean Gy):", per_slice[:3], "...", per_slice[-3:])
    print("z spacing unique:", sorted(set(np.round(np.diff(zs), 2))))
    T = model_masks(pid, zs, x0, y0, dr, dc, shape)
    # same check as the metrics: model vs clinical overlap, to confirm both masks sit on one grid
    dice = lambda a, b: float(2 * (a & b).sum() / (a.sum() + b.sum()))
    ez = np.where(clin["rectum"].any((1, 2)))[0]
    doc = T["colon"].copy()
    doc[:ez.min()] = False
    doc[ez.max() + 1:] = False
    own = np.zeros(shape, bool)
    pz = np.where(T["prostate"].any((1, 2)))[0]
    cut = T["colon"].copy()
    cut[:pz.min()] = False
    cut[pz.max() + 1:] = False
    if cut.any():
        lab, _ = ndimage.label(cut)
        own = lab == lab[tuple(np.argwhere(cut)[0])]

    ml = dr * dc * dz / 1000
    masks = {"planning_target": ptv, "clinical_prostate": clin["prostate"], "model_prostate_gland": T["prostate"],
             "clinical_rectum": clin["rectum"], "model_rectum_docslices": doc, "model_rectum_prostate_v1": own,
             "clinical_bladder": clin["bladder"], "model_bladder": T["bladder"]}
    res = {"patient": pid, "method": method, "pyRadPlan": PYRADPLAN_VERSION,
           "plan": {"rx_gy": RX, "fractions": FRACTIONS, "gantry": GANTRY, "bixel_mm": 7, "dose_grid_mm": 5, "target_margin_mm": MARGIN_MM,
                    "engine": "SVDPB", "normalization": "target D95 = 60 Gy", "scale_factor": round(scale, 4),
                    "raw_target_mean": round(raw_mean, 3), "target_d2_over_d98": round(homogeneity, 3),
                    "plan_usable": bool(homogeneity < 1.25),
                    **({"body_contour": body_source, "zero_dose_share_near_target": zero_share} if body else {})},
           "dice_check": {"prostate": dice(clin["prostate"], T["prostate"]), "bladder": dice(clin["bladder"], T["bladder"]),
                          "rectum_docslices": dice(clin["rectum"], doc)},
           "seconds": None, "structures": {}}
    for k, m in masks.items():
        res["structures"][k] = dvh_points(dose, m, ml)
    for a, b in (("model_rectum_docslices", "clinical_rectum"), ("model_rectum_prostate_v1", "clinical_rectum"),
                 ("model_bladder", "clinical_bladder")):
        if res["structures"][a] and res["structures"][b]:
            res.setdefault("model_minus_clinical", {})[a] = {
                k: round(res["structures"][a][k] - res["structures"][b][k], 2)
                for k in ("mean_gy", "v40_cm3", "v50_cm3", "v57_cm3", "v60_cm3", "v40_pct", "v50_pct", "v57_pct", "v60_pct")}

    edges = np.arange(0, 70.5, 0.5)
    with open(out / "dvh.csv", "w") as f:
        f.write("dose_gy," + ",".join(masks) + "\n")
        for e in edges:
            f.write(f"{e}," + ",".join(f"{(dose[m] >= e).mean() * 100:.2f}" if m.any() else "" for m in masks.values()) + "\n")

    # QC sheet: dose with contours (axial and sagittal through the clinical prostate centre), DVH
    cz, cy, cx = (int(round(v)) for v in np.argwhere(clin["prostate"]).mean(0))
    hu = None
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1, 1, 1.15]})
    img = sitk.GetArrayFromImage(ct.cube_hu)
    for a, sl, title in ((ax[0], np.s_[cz, :, :], "axial"), (ax[1], np.s_[:, :, cx], "sagittal")):
        base = img[sl] if title == "axial" else img[sl][::-1]
        flip = (lambda x: x) if title == "axial" else (lambda x: x[::-1])
        a.imshow(base, cmap="gray", vmin=-200, vmax=300, aspect="auto" if title == "axial" else dz / dr)
        dd = np.ma.masked_less(flip(dose[sl]), 0.3 * RX)
        a.imshow(dd, cmap="jet", alpha=0.35, vmin=0.3 * RX, vmax=1.07 * RX, aspect="auto" if title == "axial" else dz / dr)
        for m, col in ((clin["prostate"], "orange"), (clin["rectum"], "orange"), (clin["bladder"], "orange"),
                       (T["prostate"], "#1f77b4"), (own, "#1f77b4"), (T["bladder"], "#1f77b4")):
            if flip(m[sl]).any():
                a.contour(flip(m[sl]), [0.5], colors=col, linewidths=1)
        a.contour(flip(dose[sl]), [0.95 * RX], colors="white", linewidths=0.8, linestyles="--")
        a.set_title(f"{title} slice", fontsize=8)
        a.axis("off")
        if title == "axial":
            a.set_xlim(cx - 90, cx + 90)
            a.set_ylim(cy + 80, cy - 80)
        else:
            a.set_xlim(cy - 110, cy + 110)
    for k, col, ls in (("clinical_rectum", "orange", "-"), ("model_rectum_docslices", "#1f77b4", "--"),
                       ("model_rectum_prostate_v1", "#1f77b4", "-"), ("clinical_bladder", "#C00000", "-"),
                       ("model_bladder", "#C00000", "--"), ("clinical_prostate", "black", "-")):
        m = masks[k]
        if m.any():
            ax[2].plot(edges, [(dose[m] >= e).mean() * 100 for e in edges], color=col, ls=ls, lw=1.2, label=PLAIN[k])
    ax[2].set_xlabel("Dose (Gy)")
    ax[2].set_ylabel("Volume (%)")
    ax[2].legend(fontsize=7)
    ax[2].grid(alpha=0.3)
    ax[2].set_title("Share of each structure receiving at least a given dose", fontsize=8)
    fig.suptitle(f"{pid}: one research plan (60 Gy in 20 sessions) made on the doctor's contours, read on the doctor's and on the program's contours\n"
                 "Dose in colour from 18 Gy; orange lines = doctor, blue lines = program, dashed white = 57 Gy", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "qc.png", dpi=130)
    res["seconds"] = round(time.time() - t0)
    (out / "dose_metrics.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("plan", "dice_check", "model_minus_clinical", "seconds")}, indent=1))
    print(out)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: dose_pilot_v1.py <patient id>")
    main(sys.argv[1], body=False, out_root=OUT, method="dose-pilot-v1")
