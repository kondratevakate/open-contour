"""Dose pilot with a body contour (method dose-pilot-v2).

Same recipe and the same reading as dose-pilot-v1, with one change: the patient outline is added to the
structure set (dose_pilot_v1.add_body), so that dose is computed in all tissue and not only inside the
drawn structures. Why: pyRadPlan 0.9.0 computes dose only in voxels that belong to some structure; in
dose-pilot-v1 all tissue between the structures was exactly 0 Gy (audit finding F1, 2026-11-29), which
makes its dose numbers outside the planning target invalid. A run stops with an error if more than 1% of
body voxels within 30 mm of the target are exactly 0 Gy.
The v1 output folder is kept untouched for comparison.

Output: <DATA>/projects/open-contour/dose-pilot-v2/<pid>/ dose_metrics.json, dvh.csv, qc.png, dose npz.
Run in the pyRadPlan venv (WSL): python -I dose_pilot_v2.py Prostate-AEC-101
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I leaves the script folder off sys.path
import dose_pilot_v1 as V1  # noqa: E402

OUT = V1.DATA / "projects/open-contour/dose-pilot-v2"

if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: dose_pilot_v2.py <patient id>")
    V1.main(sys.argv[1], body=True, out_root=OUT, method="dose-pilot-v2")
