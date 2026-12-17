"""Unit tests for the T1 agreement metrics on synthetic masks (no patient data)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pelvic_case_retrieval.t1_reader_agreement import (  # noqa: E402
    MASK_RE, crop_to_union, dice, hd95_and_mean_surface_distance)


def cube(shape, lo, hi):
    m = np.zeros(shape, dtype=bool)
    m[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = True
    return m


def test_dice_identical_disjoint_and_empty():
    a = cube((20, 20, 20), (5, 5, 5), (10, 10, 10))
    b = cube((20, 20, 20), (12, 12, 12), (15, 15, 15))
    assert dice(a, a) == 1.0
    assert dice(a, b) == 0.0
    assert np.isnan(dice(np.zeros_like(a), np.zeros_like(a)))


def test_dice_half_overlap():
    a = cube((20, 20, 20), (0, 0, 0), (10, 10, 10))
    b = cube((20, 20, 20), (5, 0, 0), (15, 10, 10))
    assert dice(a, b) == pytest.approx(0.5)


def test_surface_distance_uses_spacing():
    a = cube((30, 30, 30), (5, 5, 5), (15, 15, 15))
    b = cube((30, 30, 30), (5, 5, 8), (15, 15, 18))  # shifted by 3 voxels along the third axis
    hd95_iso, msd_iso = hd95_and_mean_surface_distance(a, b, (1.0, 1.0, 1.0))
    hd95_thick, _ = hd95_and_mean_surface_distance(a, b, (1.0, 1.0, 2.5))
    assert hd95_iso == pytest.approx(3.0)
    assert hd95_thick == pytest.approx(7.5)
    assert 0 < msd_iso < 3.0
    assert hd95_and_mean_surface_distance(a, a, (1.0, 1.0, 1.0)) == (0.0, 0.0)


def test_crop_keeps_metrics():
    a = cube((40, 40, 40), (10, 10, 10), (20, 20, 20))
    b = cube((40, 40, 40), (12, 10, 10), (22, 20, 20))
    ca, cb = crop_to_union(a, b)
    assert ca.shape != a.shape
    assert dice(ca, cb) == dice(a, b)


def test_mask_name_pattern():
    assert MASK_RE.match("mask_prostate_radres_2.nii.gz").groups() == ("prostate", "radres", "2")
    assert MASK_RE.match("mask_urethra_medstudent_3.nii.gz")
    assert MASK_RE.match("mask_bladder_rad_1.nii.gz") is None
