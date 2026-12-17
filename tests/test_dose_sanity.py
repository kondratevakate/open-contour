"""Regression test for the masked-dose bug (audit 2026-11-29, finding F1).

pyRadPlan computed dose only inside the union of the drawn structures, so tissue between them
got exactly 0 Gy. A physical dose (smooth falloff) must pass the checks; the same dose with the
outside of the structures zeroed must fail.
"""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pilot"))

from check_dose_sanity import check_dose  # noqa: E402

RX = 60.0
SP = (3.0, 1.0, 1.0)


def _phantom():
    shape = (40, 120, 120)
    zz, yy, xx = np.ogrid[: shape[0], : shape[1], : shape[2]]
    zc, yc, xc = 20, 60, 60
    r = np.sqrt(((zz - zc) * SP[0]) ** 2 + ((yy - yc) * SP[1]) ** 2 + ((xx - xc) * SP[2]) ** 2)
    target = r <= 20
    # rectum-like structure behind the target, the only other drawn VOI
    rectum = np.sqrt(((zz - zc) * SP[0]) ** 2 + ((yy - 95) * SP[1]) ** 2 + ((xx - xc) * SP[2]) ** 2) <= 10
    ptv = r <= 27  # 7 mm margin, as in dose_pilot_v1
    # physical dose: uniform Rx in the PTV blurred by a ~3 mm sigma penumbra, plus a low-dose bath
    dose = ndimage.gaussian_filter(ptv.astype(np.float32) * RX * 1.02, sigma=[1.0, 3.0, 3.0]) + 2.0
    return dose, target, rectum, ptv


def test_physical_dose_passes():
    dose, target, _, _ = _phantom()
    r = check_dose(dose, SP, rx=RX, target=target)
    assert r["ok"], r["fail"]


def test_dose_only_inside_structures_fails():
    dose, target, rectum, ptv = _phantom()
    masked = np.where(ptv | rectum, dose, 0.0)  # what pyRadPlan returned without BODY
    r = check_dose(masked, SP, rx=RX, target=target)
    assert not r["ok"]
    assert any(f.startswith("C1") for f in r["fail"])


def test_crop_mode_uses_hot_region_and_catches_zeros():
    dose, _, rectum, ptv = _phantom()
    assert check_dose(dose, SP, rx=RX)["ok"]
    assert not check_dose(np.where(ptv | rectum, dose, 0.0), SP, rx=RX)["ok"]


def test_uncovered_own_target_fails():
    dose, target, _, _ = _phantom()
    r = check_dose(dose * 0.7, SP, rx=RX, target=target)
    assert any(f.startswith("C3") for f in r["fail"])


def test_rx_must_be_explicit():
    dose, target, _, _ = _phantom()
    with pytest.raises(ValueError):
        check_dose(dose, SP, rx=None, target=target)
