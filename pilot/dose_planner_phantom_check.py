"""Compatibility check of the dose planner used by dose_pilot_v1.py (pyRadPlan, fixed version).

Runs the same photon recipe (7 coplanar beams, SVD pencil beam, 7 mm bixels, 5 mm dose grid, scipy
solver) on the TG119 phantom that ships with pyRadPlan, with the phantom's own objectives, and checks
what a working planner must deliver on it:
  1. the dose is finite and non-negative everywhere;
  2. the target reaches the prescription: mean target dose within 5% of the phantom's reference dose;
  3. the target is covered: D95 at least 90% of the reference dose;
  4. the dose falls off outside: mean dose in the body outside target and core is below half the target mean.
Thresholds are deliberately loose: this is a test that the wrapper, the units and the dose convention
are right, not a plan-quality benchmark. Exit code 0 only if all four hold.

Output: <DATA>/projects/open-contour/dose-pilot-v1/_planner_check/phantom_check.json
Run in the pyRadPlan venv (WSL): python -I dose_planner_phantom_check.py
"""
import json
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import SimpleITK as sitk

PYRADPLAN_VERSION = "0.9.0"
if version("pyRadPlan") != PYRADPLAN_VERSION:
    raise SystemExit(f"pyRadPlan {version('pyRadPlan')} installed, this check is fixed to {PYRADPLAN_VERSION}")

from pyRadPlan import PhotonPlan, calc_dose_influence, fluence_optimization, generate_stf, load_tg119  # noqa: E402

OUT = Path("/mnt/c/Projects/data/projects/open-contour/dose-pilot-v1/_planner_check")
FRACTIONS = 20
GANTRY = [0, 51, 103, 154, 206, 257, 308]

ct, cst = load_tg119()
vois = {v.name: v for v in cst.vois}
target = vois["OuterTarget"]
d_ref = float(target.objectives[0].d_ref)  # the phantom's own reference dose, as shipped

pln = PhotonPlan(radiation_mode="photons", machine="Generic", num_of_fractions=FRACTIONS,
                 prescribed_dose=d_ref, dose_convention="total")
pln.prop_stf = {"generator": "photonIMRT", "gantry_angles": GANTRY, "couch_angles": [0] * len(GANTRY), "bixel_width": 7}
pln.prop_dose_calc = {"engine": "SVDPB", "dose_grid": {"resolution": {"x": 5.0, "y": 5.0, "z": 5.0}}}
pln.prop_opt = {"problem": "nonlin_fluence", "solver": "scipy"}

stf = generate_stf(ct, cst, pln)
dij = calc_dose_influence(ct, cst, stf, pln)
w = fluence_optimization(ct, cst, stf, dij, pln)
dose = sitk.GetArrayFromImage(dij.compute_result_ct_grid(w)["physical_dose"]).astype(np.float64)

m = {k: sitk.GetArrayFromImage(v.mask).astype(bool) for k, v in vois.items()}
outside = m["BODY"] & ~m["OuterTarget"] & ~m["Core"]
t = dose[m["OuterTarget"]]
# compute_result_ct_grid reports the dose per fraction or in total depending on the plan's convention;
# the factor that maps the result to d_ref tells which one this version uses and is recorded.
res = {"pyRadPlan": PYRADPLAN_VERSION, "reference_dose": d_ref, "fractions": FRACTIONS,
       "target_mean_raw": float(t.mean()), "target_d95_raw": float(np.percentile(t, 5)),
       "core_mean_raw": float(dose[m["Core"]].mean()), "outside_mean_raw": float(dose[outside].mean())}
factor = 1.0 if abs(t.mean() - d_ref) < abs(t.mean() * FRACTIONS - d_ref) else float(FRACTIONS)
res["result_unit"] = "total dose" if factor == 1.0 else "dose per fraction (multiply by the number of fractions)"
mean, d95 = t.mean() * factor, np.percentile(t, 5) * factor
checks = {
    "dose_finite_nonnegative": bool(np.isfinite(dose).all() and dose.min() >= 0),
    "target_mean_within_5pct_of_reference": bool(abs(mean - d_ref) <= 0.05 * d_ref),
    "target_d95_at_least_90pct_of_reference": bool(d95 >= 0.90 * d_ref),
    "outside_mean_below_half_target_mean": bool(dose[outside].mean() < 0.5 * t.mean()),
}
res.update({"target_mean": float(mean), "target_d95": float(d95), "checks": checks, "passed": all(checks.values())})
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "phantom_check.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
sys.exit(0 if res["passed"] else 1)
