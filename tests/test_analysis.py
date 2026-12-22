"""Grain map, grain table and the distortion estimate on constructed inputs."""

import numpy as np
import pytest

from strain4d.analysis import (
    correct_distortion,
    distortion_note,
    distortion_switch,
    estimate_distortion,
    export_csv,
    grain_table,
    segment_grains,
)
from strain4d.detect import median_smooth
from synthetic import as_result

SHAPE = (60, 80)


@pytest.fixture(scope="module")
def grains():
    """Three grains of different orientation: (region, labels, boundaries, table)."""
    rng = np.random.default_rng(3)
    yy, xx = np.indices(SHAPE)
    region = np.where(xx < 30, 0, np.where(yy < 35, 1, 2))
    rot = np.array([-2.0, 0.0, 3.0])[region] + rng.normal(0, 0.05, SHAPE)
    valid = rng.random(SHAPE) > 0.02
    labels, boundaries = segment_grains(np.where(valid, rot, np.nan), valid)
    ones = np.ones(SHAPE)
    maps = {"valid": valid, "rot_deg": rot, "g1_px": 32 * ones, "g2_px": 32 * ones, "angle_deg": 90 * ones,
            "dd1_pct": 0 * ones, "dd2_pct": 0 * ones, "n_peaks": 9 * ones, "resid": 0.3 * ones}
    return region, labels, boundaries, grain_table(labels, maps, scan_step_nm=10.0)


@pytest.fixture(scope="module")
def stretched():
    """Square lattices at random rotations, seen through a stretched projector: (result, U)."""
    t = np.radians(20.0)
    axis = np.array([np.cos(t), np.sin(t)])
    U = np.eye(2) + 0.004 * (2 * np.outer(axis, axis) - np.eye(2))  # +0.4 % along 20 deg, -0.4 % across
    angles = np.random.default_rng(3).uniform(-0.1, 0.1, 200)
    squares = [32.0 * np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) for a in angles]
    return as_result(np.array(squares) @ U), U


def test_grains(grains):
    region, labels, boundaries, table = grains
    assert labels.max() == 3, labels.max()
    for r in range(3):
        counts = np.bincount(labels[region == r], minlength=4)
        assert counts.max() / counts.sum() > 0.99, (r, counts)
    assert 0 < boundaries.mean() < 0.05

    assert [row["grain"] for row in table] == [1, 2, 3]
    assert sorted(round(row["rot_deg"]) for row in table) == [-2, 0, 3]
    assert abs(sum(row["area_um2"] for row in table) - 60 * 80 * 1e-4) < 1e-9


def test_distortion(stretched):
    raw, U_true = stretched
    found = estimate_distortion(raw)
    assert abs(found["stretch_pct"] - 0.4) < 1e-6 and abs(found["angle_deg"] - 20.0) < 1e-6, found
    assert abs(found["g_px"] - 32.0 * np.sqrt(np.linalg.det(U_true))) < 1e-9
    corrected = correct_distortion(raw, found["U"])
    fixed = corrected["G"]
    lengths = np.linalg.norm(fixed, axis=2)
    assert np.allclose(lengths[:, 0], lengths[:, 1], rtol=1e-12)
    assert np.allclose((fixed[:, 0] * fixed[:, 1]).sum(axis=1), 0, atol=1e-9)
    # a corrected result says so, the measured one does not, and it cannot be corrected twice
    assert distortion_note(raw) is None and "0.40 % along 20°" in distortion_note(corrected)
    with pytest.raises(ValueError, match="already been corrected"):
        correct_distortion(corrected, found["U"])

    # the switch: off = the very same result and no note; on = the corrected copy and its note
    off, no_note = distortion_switch(raw, False)
    on, note = distortion_switch(raw, True)
    assert off is raw and no_note is None
    assert np.allclose(on["G"], fixed, rtol=1e-12) and note == distortion_note(corrected)


def test_csv_export(tmp_path, grains, stretched):
    """Exports of corrected values get their own file name and carry the note."""
    table = grains[3]
    _, note = distortion_switch(stretched[0], True)
    plain = export_csv(tmp_path / "grains.csv", table)
    marked = export_csv(tmp_path / "grains.csv", table, note=note)
    assert plain.name == "grains.csv" and marked.name == "grains_undistorted.csv"
    plain_text, marked_text = plain.read_text(encoding="utf-8"), marked.read_text(encoding="utf-8")
    assert "note" not in plain_text.splitlines()[0] and marked_text.splitlines()[0].endswith(",note")
    assert note in marked_text
    assert len(plain_text.splitlines()) == 1 + len(table)


def test_median_smooth():
    image = np.zeros((6, 7))
    image[2, 3] = 9.0
    image[4, 4] = np.nan
    smooth = median_smooth(image, 3)
    assert smooth.shape == image.shape and smooth[2, 3] == 0
    assert np.array_equal(np.isnan(smooth), np.isnan(image))
    with pytest.raises(ValueError, match="odd"):
        median_smooth(image, 4)
