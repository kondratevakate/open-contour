"""Plan made on the model's prostate, with a body contour (method dose-plan-on-model-v2).

Same recipe and reading as dose-plan-on-model-v1 plus the marker reading of
dose-plan-on-model-markers-v1, with one change: the patient outline is added to the structure set
(dose_pilot_v1.add_body), so that dose is computed in all tissue. In v1 the part of the doctor's prostate
outside the model prostate + 7 mm and outside every drawn structure was exactly 0 Gy because no dose was
computed there (audit finding F1, 2026-11-29); v1 dose numbers are invalid and kept only for comparison.
With the outline, the frozen primary measure (D98 of the doctor's prostate) can be read again.
A run stops with an error if more than 1% of body voxels within 30 mm of the target are exactly 0 Gy.

Output: <DATA>/projects/open-contour/dose-plan-on-model-v2/<pid>/ dose_metrics.json (with a "markers"
block), dose_crop.npz, qc.png, qc_markers.png.
Run in the pyRadPlan venv (WSL): python -I dose_plan_on_model_v2.py Prostate-AEC-101
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I leaves the script folder off sys.path
import dose_plan_on_model_markers_v1 as M  # noqa: E402

OUT = M.P.V1.DATA / "projects/open-contour/dose-plan-on-model-v2"


def markers(ctx):
    res = M.markers(ctx)
    res["method_followup"] = "marker rule of prostate-markers-v1, read on the dose of dose-plan-on-model-v2"
    return res


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: dose_plan_on_model_v2.py <patient id>")
    M.P.main(sys.argv[1], body=True, out_root=OUT, method="dose-plan-on-model-v2", extra=markers)
