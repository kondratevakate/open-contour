"""Target coverage when the plan is made on the model's prostate (method dose-plan-on-model-v1).

Question: if a clinic planned on the open model's prostate instead of the doctor's, what dose would the
doctor's prostate receive? Rules fixed on 2026-11-27, before any result was seen:
  - the plan recipe is exactly that of dose-pilot-v1 (same beams, grid, objectives, 60 Gy in 20
    fractions, 7 mm planning margin, pyRadPlan version); the only change is the structure the target is
    built from: the TotalSegmentator 2.18.0 prostate, grown by the same 7 mm;
  - the plan is scaled so that 95% of the MODEL prostate gets 60 Gy (the planner only sees its own target);
  - a plan is accepted if D2/D98 of the model prostate is below 1.25 (same rule as dose-pilot-v1);
  - read on the DOCTOR's prostate: D98, D95, mean, and the share of its volume receiving at least 57 Gy
    (95% of the prescription). Primary measure: D98 of the doctor's prostate; a patient counts as
    under-covered if that D98 is below 57 Gy. The same numbers under the doctor's own plan are in
    dose-pilot-v1 and serve as the paired control;
  - rectum and bladder (doctor's contours) are read on the same dose, in cm3 above 40, 50, 57 and 60 Gy.
The doctor's rectum and bladder remain the planning constraints, as in dose-pilot-v1, so the comparison
isolates the target contour. This is a research plan from an open planner, not a clinical plan.

Output: <DATA>/projects/open-contour/dose-plan-on-model-v1/<pid>/ dose_metrics.json, qc.png.
Run in the pyRadPlan venv (WSL): python -I dose_plan_on_model_v1.py Prostate-AEC-002
"""
import io
import json
import shutil
import sys
import tempfile
import time
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I leaves the script folder off sys.path
import dose_pilot_v1 as V1  # noqa: E402  (frozen recipe and helpers; its main() is not called)

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pydicom  # noqa: E402
import SimpleITK as sitk  # noqa: E402
from pyRadPlan import PhotonPlan, calc_dose_influence, fluence_optimization, generate_stf, load_patient  # noqa: E402
from pyRadPlan.cst import create_voi  # noqa: E402
from pyRadPlan.optimization.objectives import SquaredDeviation, SquaredOverdosing  # noqa: E402
from scipy import ndimage  # noqa: E402

OUT = V1.DATA / "projects/open-contour/dose-plan-on-model-v1"
RX, FRACTIONS, MARGIN_MM, COVER_GY = V1.RX, V1.FRACTIONS, V1.MARGIN_MM, 0.95 * V1.RX


def main(pid, *, body, out_root, method, extra=None):
    """body, out_root and method have no defaults on purpose: dose-plan-on-model-v1 is body=False, the v2
    method (dose_plan_on_model_v2.py) is body=True in its own folder. extra(ctx) returns keys that are added
    to the result (e.g. the marker check); the plan and the numbers of the method are not touched by it."""
    t0 = time.time()
    out = out_root / pid
    out.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="dose-pom-"))
    try:
        (work / "dicom").mkdir()
        for mod in ("CT", "RTSTRUCT"):
            with zipfile.ZipFile(V1.DL / f"{pid}_{mod}.zip") as z:
                for n in z.namelist():
                    if n.endswith(".dcm"):
                        (work / "dicom" / f"{mod}_{Path(n).name}").write_bytes(z.read(n))
        ct, cst = load_patient(work / "dicom")
        files = [pydicom.dcmread(io.BytesIO(p.read_bytes()), stop_before_pixels=True) for p in (work / "dicom").rglob("*.dcm")]
        cts = sorted((d for d in files if d.Modality == "CT"), key=lambda d: float(d.ImagePositionPatient[2]))
    finally:
        shutil.rmtree(work, ignore_errors=True)

    zs = np.array([float(d.ImagePositionPatient[2]) for d in cts])
    x0, y0 = float(cts[0].ImagePositionPatient[0]), float(cts[0].ImagePositionPatient[1])
    dr, dc = (float(v) for v in cts[0].PixelSpacing)
    dz = float(np.median(np.diff(zs)))
    if np.ptp(np.diff(zs)) > 0.01 * dz:
        raise SystemExit(f"{pid}: uneven CT slice spacing; a slice is missing")
    shape = (len(cts), cts[0].Rows, cts[0].Columns)
    T = V1.model_masks(pid, zs, x0, y0, dr, dc, shape)
    if not T["prostate"].any():
        raise SystemExit(f"{pid}: model prostate is empty")

    types = {"prostate": "TARGET", "rectum": "OAR", "bladder": "OAR", "femur_head_l": "OAR", "femur_head_r": "OAR"}
    names = [v.name.lower() for v in cst.vois]
    for name in ("prostate", "rectum", "bladder"):
        if name not in names:
            raise SystemExit(f"{pid}: structure {name} missing; found {names}")
    clin_prostate = None
    for i, v in enumerate(cst.vois):
        t = types.get(v.name.lower())
        if v.name.lower() == "prostate":
            clin_prostate = sitk.GetArrayFromImage(v.mask).astype(bool)
            if clin_prostate.shape != shape:
                raise SystemExit(f"grid mismatch: clinical mask {clin_prostate.shape}, CT {shape}")
            if not clin_prostate.any():
                raise SystemExit(f"{pid}: clinical prostate contour is empty")
            m = T["prostate"]  # the only change against dose-pilot-v1: the target is built from the model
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
    vois["prostate"].objectives = [SquaredDeviation(priority=1000, d_ref=RX, quantity="physical_dose")]
    vois["rectum"].objectives = [SquaredOverdosing(priority=30, d_max=50.0, quantity="physical_dose")]
    vois["bladder"].objectives = [SquaredOverdosing(priority=20, d_max=50.0, quantity="physical_dose")]
    for f in ("femur_head_l", "femur_head_r"):
        if f in vois:
            vois[f].objectives = [SquaredOverdosing(priority=10, d_max=30.0, quantity="physical_dose")]

    body_mask, body_source = V1.add_body(ct, cst) if body else (None, None)

    pln = PhotonPlan(radiation_mode="photons", machine="Generic", num_of_fractions=FRACTIONS,
                     prescribed_dose=RX, dose_convention="total")
    pln.prop_stf = {"generator": "photonIMRT", "gantry_angles": V1.GANTRY, "couch_angles": [0] * len(V1.GANTRY),
                    "bixel_width": 7}
    pln.prop_dose_calc = {"engine": "SVDPB", "dose_grid": {"resolution": {"x": 5.0, "y": 5.0, "z": 5.0}}}
    pln.prop_opt = {"problem": "nonlin_fluence", "solver": "scipy"}
    stf = generate_stf(ct, cst, pln)
    dij = calc_dose_influence(ct, cst, stf, pln)
    w = fluence_optimization(ct, cst, stf, dij, pln)
    dose = sitk.GetArrayFromImage(dij.compute_result_ct_grid(w)["physical_dose"]).astype(np.float64)
    if dose.shape != shape:
        raise SystemExit(f"grid mismatch: dose {dose.shape}, CT {shape}")

    basis = T["prostate"]
    scale = RX / float(np.percentile(dose[basis], 5))
    dose *= scale
    homogeneity = float(np.percentile(dose[basis], 98) / np.percentile(dose[basis], 2))
    zero_share = None
    if body:
        zero_share = V1.zero_dose_share(dose, body_mask, sitk.GetArrayFromImage(vois["prostate"].mask).astype(bool), (dz, dr, dc))
        if zero_share > 0.01:
            raise SystemExit(f"{pid}: {zero_share:.1%} of body voxels within {V1.NEAR_MM:.0f} mm of the target are exactly 0 Gy; dose was not computed there")
    clin = {k: sitk.GetArrayFromImage(vois[k].mask).astype(bool) for k in ("rectum", "bladder")}
    ml = dr * dc * dz / 1000
    masks = {"model_prostate_plan_basis": basis, "clinical_prostate": clin_prostate,
             "clinical_rectum": clin["rectum"], "clinical_bladder": clin["bladder"]}
    d_clin = dose[clin_prostate]
    res = {"patient": pid, "method": method, "pyRadPlan": V1.PYRADPLAN_VERSION,
           "plan": {"planned_on": "TotalSegmentator 2.18.0 prostate + 7 mm", "rx_gy": RX, "fractions": FRACTIONS,
                    "normalization": "model prostate D95 = 60 Gy", "scale_factor": round(scale, 4),
                    "target_d2_over_d98": round(homogeneity, 3), "plan_usable": bool(homogeneity < 1.25),
                    **({"body_contour": body_source, "zero_dose_share_near_target": zero_share} if body else {})},
           "clinical_prostate_coverage": {"d98_gy": float(np.percentile(d_clin, 2)), "d95_gy": float(np.percentile(d_clin, 5)),
                                          "mean_gy": float(d_clin.mean()), "min_gy": float(d_clin.min()),
                                          "share_at_or_above_57gy_pct": float((d_clin >= COVER_GY).mean() * 100),
                                          "ml_below_57gy": float((d_clin < COVER_GY).sum() * ml),
                                          "under_covered": bool(np.percentile(d_clin, 2) < COVER_GY)},
           "volumes_ml": {"clinical_prostate": round(float(clin_prostate.sum() * ml), 1), "model_prostate": round(float(basis.sum() * ml), 1)},
           "structures": {k: V1.dvh_points(dose, m, ml) for k, m in masks.items()}}

    cz, cy, cx = (int(round(v)) for v in np.argwhere(clin_prostate).mean(0))
    img = sitk.GetArrayFromImage(ct.cube_hu)
    fig, ax = plt.subplots(1, 2, figsize=(9, 4.4))
    for a, sl, title in ((ax[0], np.s_[cz, :, :], "axial"), (ax[1], np.s_[:, :, cx], "sagittal")):
        flip = (lambda x: x) if title == "axial" else (lambda x: x[::-1])
        asp = "auto" if title == "axial" else dz / dr
        a.imshow(flip(img[sl]), cmap="gray", vmin=-200, vmax=300, aspect=asp)
        a.imshow(np.ma.masked_less(flip(dose[sl]), 0.3 * RX), cmap="jet", alpha=0.35, vmin=0.3 * RX, vmax=1.07 * RX, aspect=asp)
        for m, col in ((clin_prostate, "orange"), (basis, "#1f77b4")):
            if flip(m[sl]).any():
                a.contour(flip(m[sl]), [0.5], colors=col, linewidths=1.1)
        a.contour(flip(dose[sl]), [COVER_GY], colors="white", linewidths=0.9, linestyles="--")
        a.set_title(title, fontsize=8)
        a.axis("off")
        if title == "axial":
            a.set_xlim(cx - 90, cx + 90)
            a.set_ylim(cy + 80, cy - 80)
        else:
            a.set_xlim(cy - 110, cy + 110)
    c = res["clinical_prostate_coverage"]
    fig.suptitle(f"{pid}: plan made on the program's prostate + 7 mm (blue), read on the doctor's prostate (orange)\n"
                 f"dashed white = 57 Gy; doctor's prostate: D98 {c['d98_gy']:.1f} Gy, {c['share_at_or_above_57gy_pct']:.0f}% at 57 Gy or more, "
                 f"{c['ml_below_57gy']:.1f} ml below", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "qc.png", dpi=120)
    plt.close(fig)
    if extra is not None:
        res.update(extra({"pid": pid, "out": out, "dose": dose, "ct_hu": img, "clinical": clin_prostate,
                          "model": basis, "spacing": (dz, dr, dc)}))
    res["seconds"] = round(time.time() - t0)
    (out / "dose_metrics.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("plan", "clinical_prostate_coverage", "volumes_ml", "seconds")}, indent=1))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: dose_plan_on_model_v1.py <patient id>")
    main(sys.argv[1], body=False, out_root=OUT, method="dose-plan-on-model-v1")
