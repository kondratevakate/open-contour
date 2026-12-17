"""Physical sanity checks on a computed dose cube, run BEFORE any dose number is reported.

Why this exists (audit 2026-11-29, docs/AUDIT_prostate_cspaper_2026-11-29.md, finding F1):
pyRadPlan 0.9.0 computes dose only on the union of the VOI masks it is given. Without a BODY
structure, every voxel outside the drawn organs got exactly 0 Gy, a few millimetres from a 60 Gy
target. No photon beam does that; the zeros produced the "D98 = 0" and "17 ml under-dosed"
results of experiments 3 to 6.

Checks (each returns a measured value and a pass/fail):
  C1 no_zero_near_target  - share of voxels with dose < 1e-3 Gy in the shell 0-15 mm outside the
                            target. A beam that delivers Rx to the target crosses this tissue, so the
                            expected share is 0. The prostate lies deep in the pelvis, so a 15 mm
                            shell is inside the body (assumption; pass `body` to enforce it).
  C2 falloff_plausible    - median dose in the shell 0-5 mm outside the target must be at least
                            0.5 * Rx. Megavoltage photon penumbra is several millimetres wide, so
                            dose just outside a PTV edge is a large fraction of Rx (threshold is my
                            estimate, deliberately loose; it catches cliffs, not mediocre plans).
  C3 own_target_covered   - D98 of the target the plan was optimised on must be at least 0.9 * Rx.
                            A plan that cannot cover its own target is broken, not "under-dosing".
                            Skipped when no target mask is given (crop mode).

Reference ranges from published work (verified on PubMed 2026-11-29), for setting expectations of
the target coverage when plans are made on auto-contours and evaluated on clinical contours:
  - Kawula et al. 2022, Radiat Oncol 17:21, doi:10.1186/s13014-022-01985-9: DSC 0.87 prostate;
    prostate D/V parameters within 2% and 3 Gy of the reference plan in all but one case.
  - Arjmandi et al. 2025, J Appl Clin Med Phys 26:e14569, doi:10.1002/acm2.14569: IMRT PTV D95
    77.6-77.7 Gy for all three contour sets.
  - Yan et al. 2023, J Appl Clin Med Phys 24:e13809, doi:10.1002/acm2.13809: PTV D95 change
    0.03% to -2.85% with auto OARs.
These studies have Dice 0.83-0.87; our model has Dice 0.65 and half the volume, so a larger
deficit is expected, but a minimum dose of exactly 0 Gy inside the clinical prostate is not.

Usage (read-only on outputs):
  python pilot/check_dose_sanity.py doctor  Prostate-AEC-001 Prostate-AEC-101 ...
  python pilot/check_dose_sanity.py crop    Prostate-AEC-006 ...
Exit code 1 if any patient fails.
"""
from __future__ import annotations

import json
import sys

import numpy as np
from scipy import ndimage

ZERO_GY = 1e-3
SHELL_ZERO_MM = 15.0
SHELL_FALLOFF_MM = 5.0
FALLOFF_MIN_FRACTION = 0.5
D98_MIN_FRACTION = 0.9
ROOT = "C:/Projects/data/projects/open-contour/"


def _crop(target: np.ndarray, spacing_zyx, pad_mm: float):
    idx = np.argwhere(target)
    if idx.size == 0:
        raise ValueError("empty target mask")
    pad = np.ceil(pad_mm / np.asarray(spacing_zyx, float)).astype(int) + 1
    lo = np.maximum(idx.min(0) - pad, 0)
    hi = np.minimum(idx.max(0) + pad + 1, target.shape)
    return tuple(slice(a, b) for a, b in zip(lo, hi))


def check_dose(dose: np.ndarray, spacing_zyx, rx: float, target: np.ndarray | None = None,
               body: np.ndarray | None = None) -> dict:
    """Run C1-C3. `spacing_zyx` is required (no default grid); `rx` is required (no default dose).

    Without `target` the region at >= 0.95 * Rx stands in for it and C3 is skipped.
    """
    if rx is None or rx <= 0:
        raise ValueError("rx must be given explicitly")
    if len(spacing_zyx) != 3:
        raise ValueError("spacing_zyx must have three values")
    dose = np.asarray(dose, dtype=np.float32)
    proxy = target is None
    tgt = (dose >= 0.95 * rx) if proxy else np.asarray(target, bool)
    if not tgt.any():
        return {"ok": False, "fail": ["no target voxels (and no voxel >= 0.95 Rx)"]}
    sl = _crop(tgt, spacing_zyx, SHELL_ZERO_MM + 2)
    d, t = dose[sl], tgt[sl]
    dist = ndimage.distance_transform_edt(~t, sampling=spacing_zyx)
    shell = (dist > 0) & (dist <= SHELL_ZERO_MM)
    near = (dist > 0) & (dist <= SHELL_FALLOFF_MM)
    if body is not None:
        b = np.asarray(body, bool)[sl]
        shell &= b
        near &= b
    out = {"proxy_target": proxy}
    fail = []
    zero_share = float((d[shell] < ZERO_GY).mean()) if shell.any() else float("nan")
    out["C1_zero_share_shell_15mm"] = round(zero_share, 4)
    if not zero_share == 0.0:
        fail.append(f"C1: {zero_share:.1%} of voxels 0-15 mm outside the target have 0 Gy")
    med = float(np.median(d[near])) if near.any() else float("nan")
    out["C2_median_shell_5mm_gy"] = round(med, 2)
    if not med >= FALLOFF_MIN_FRACTION * rx:
        fail.append(f"C2: median dose 0-5 mm outside the target is {med:.1f} Gy < {FALLOFF_MIN_FRACTION * rx:.1f}")
    if not proxy:
        d98 = float(np.percentile(d[t], 2))
        out["C3_target_d98_gy"] = round(d98, 2)
        if not d98 >= D98_MIN_FRACTION * rx:
            fail.append(f"C3: own-target D98 {d98:.1f} Gy < {D98_MIN_FRACTION * rx:.1f}")
    out["fail"] = fail
    out["ok"] = not fail
    return out


def _doctor(pid: str) -> dict:
    """Experiment 3 output: dose and clinical masks on the CT grid."""
    z = np.load(f"{ROOT}dose-pilot-v1/{pid}/dose_and_clinical_masks.npz")
    met = json.load(open(f"{ROOT}dose-pilot-v1/{pid}/dose_metrics.json"))
    rc = json.load(open(f"{ROOT}edgecases-ts2.18.0-full-prostate-clinical-style-v1/{pid}.json"))
    sp = rc["spacing_mm_zrc"]
    return check_dose(z["dose"], sp, rx=float(met["plan"]["rx_gy"]), target=z["clin_prostate"])


def _crop_file(pid: str) -> dict:
    """Experiment 6 output: dose crop around both contours, no masks saved; Rx from its metrics."""
    z = np.load(f"{ROOT}dose-plan-on-model-markers-v1/{pid}/dose_crop.npz")
    met = json.load(open(f"{ROOT}dose-plan-on-model-markers-v1/{pid}/dose_metrics.json"))
    return check_dose(z["dose"], z["spacing_zyx_mm"], rx=float(met["plan"]["rx_gy"]))


def main(argv: list[str]) -> int:
    if len(argv) < 2 or argv[0] not in ("doctor", "crop"):
        print(__doc__)
        return 2
    mode, pids = argv[0], argv[1:]
    bad = 0
    for pid in pids:
        try:
            r = _doctor(pid) if mode == "doctor" else _crop_file(pid)
        except (OSError, KeyError, ValueError) as e:
            print(pid, "ERROR", type(e).__name__, e)
            bad += 1
            continue
        bad += not r["ok"]
        print(pid, "PASS" if r["ok"] else "FAIL", {k: v for k, v in r.items() if k not in ("ok", "fail")}, r["fail"])
    print(f"{len(pids) - bad}/{len(pids)} passed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
