"""Lattice fit, strain algebra and sign conventions."""

import numpy as np
import pytest

from strain4d.detect import fit_lattice, measure, reference_lattice
from synthetic import (
    G_REF,
    N_REF,
    ORIGIN,
    SCAN,
    as_result,
    crystal_frame,
    lattices,
    rotation,
    synthetic_frames,
    true_deformation,
)

STRAIN_KEYS = ("e11_pct", "e22_pct", "e12_pct")


def test_exact():
    """Noise-free spot positions: the fit and the strain algebra must be exact."""
    rng = np.random.default_rng(0)
    hk = np.mgrid[-2:3, -2:3].reshape(2, -1).T
    Gs = lattices()
    out_G, out_o = [], []
    for G in Gs:
        keep = rng.random(len(hk)) < 0.5
        keep[np.all(hk == 0, axis=1)] = True
        pts = ORIGIN + rng.normal(0, 0.3, 2) + hk[keep] @ G
        peaks = np.column_stack([pts, rng.uniform(20, 200, len(pts))])
        peaks = peaks[np.argsort(peaks[:, 2])[::-1]]
        o, g, n, resid = fit_lattice(peaks, ORIGIN, G_REF)
        if n == 0:  # unlucky draw: too few / collinear spots
            g = np.full((2, 2), np.nan)
        else:
            assert resid < 1e-9, resid
        out_G.append(g)
        out_o.append(o)

    n_frames = len(Gs)
    fitted = np.isfinite(np.array(out_G)[:, 0, 0])
    result = {
        "indices": np.arange(n_frames),
        "n_frames": n_frames,
        "G": np.array(out_G),
        "origin": np.array(out_o),
        "n_peaks": np.where(fitted, 9, 0),
        "resid": np.where(fitted, 0.0, np.nan),
        "i0": np.ones(n_frames),
    }
    ref_mask = (np.arange(n_frames) < N_REF).reshape(SCAN)
    maps = measure(result, SCAN, dq_nm=0.1724, ref_mask=ref_mask)
    strained = ~ref_mask & maps["valid"]
    assert strained.sum() > 20
    for key, want in crystal_frame(true_deformation(), G_REF).items():
        got = maps[key][strained]
        assert np.allclose(got, want, atol=1e-9), (key, got[:3], want)
        assert np.allclose(maps[key][ref_mask & maps["valid"]], 0, atol=1e-9), key
    d_ref = 10 / (np.linalg.norm(G_REF[0]) * 0.1724)
    assert np.allclose(maps["d1_A"][ref_mask & maps["valid"]], d_ref)


def test_conventions():
    """Strain must not depend on the lattice rotation, nor signs on which vector is called g1."""
    stretch = np.eye(2) + np.array([[0.010, 0.002], [0.002, -0.005]])
    angles = np.array([0.0, 0.0, 0.0, 1.0, -2.0, 4.0, -4.0, 7.0])  # degrees; first three = reference
    G = np.array([G_REF @ np.linalg.inv(rotation(t) @ stretch if t else np.eye(2)) for t in np.radians(angles)])
    shape = (1, len(G))
    ref_mask = (angles == 0).reshape(shape) & (np.arange(len(G)) < 3).reshape(shape)

    maps = measure(as_result(G), shape, ref_mask=ref_mask)
    want = crystal_frame(stretch, G_REF)
    for key in STRAIN_KEYS:
        assert np.allclose(maps[key][0, 3:], want[key], atol=1e-9), (key, maps[key])
    assert np.allclose(maps["rot_deg"][0], angles, atol=1e-9), maps["rot_deg"]

    def trace(m):
        return m["e11_pct"] + m["e22_pct"]

    def det(m):
        return m["e11_pct"] * m["e22_pct"] - m["e12_pct"] ** 2

    # the same lattices described by other equivalent vector pairs
    for name, T in (("g1, g2 swapped", [[0, 1], [1, 0]]), ("g2 reversed", [[1, 0], [0, -1]]),
                    ("both reversed", [[-1, 0], [0, -1]])):
        other = measure(as_result(np.array(T, dtype=float) @ G), shape, ref_mask=ref_mask)
        assert np.allclose(other["rot_deg"], maps["rot_deg"], atol=1e-9), name
        # principal strains do not depend on the axes the tensor is written in
        assert np.allclose(trace(maps), trace(other), atol=1e-9), name
        assert np.allclose(det(maps), det(other), atol=1e-9), name
    both = measure(as_result(-G), shape, ref_mask=ref_mask)
    for key in STRAIN_KEYS:
        assert np.allclose(both[key], maps[key], atol=1e-9), key


def test_reference_of_two_grains_is_a_real_lattice():
    """Whole-scan reference of two grains rotated against each other."""
    G = np.array([G_REF] * 3)
    two = np.concatenate([G, G @ np.linalg.inv(rotation(0.07))])
    ref = measure(as_result(two), (1, 6))["G_ref"]
    assert np.allclose(np.linalg.norm(ref, axis=1), np.linalg.norm(G_REF, axis=1), rtol=1e-9)


def test_reference_lattice():
    """The starting lattice must come out with the same pair of vectors however the pattern is turned."""
    mean_frame = synthetic_frames(np.random.default_rng(3), N_REF).mean(axis=0)
    want = np.array([-G_REF[1], G_REF[0]])  # of the four equivalent pairs the one with g1 down and to the left
    _, G, _ = reference_lattice(mean_frame)
    assert np.abs(G - want).max() < 0.1, G
    # the pattern turned by half a turn is the same lattice: same vectors, not their negatives
    _, G_turned, _ = reference_lattice(mean_frame[::-1, ::-1])
    assert np.abs(G_turned - want).max() < 0.1, G_turned
    # a different preferred direction picks another of the four pairs
    _, G_other, _ = reference_lattice(mean_frame, g1_towards=(1.0, 1.0))
    assert np.abs(G_other - G_REF).max() < 0.1, G_other


def test_maps_of_an_oblique_lattice():
    """Lengths, their changes and the angle, for g1 and g2 of different length that are not perpendicular."""
    def lattice(g1, g2, angle):
        t = np.radians(angle)
        return np.array([[g1, 0.0], [g2 * np.cos(t), g2 * np.sin(t)]])

    G = np.array([lattice(30, 40, 70)] * 5 + [lattice(30 / 1.01, 40 / 0.98, 71)])
    result = as_result(G)
    result["resid"][1], result["n_peaks"][2] = 0.7, 3
    maps = measure(result, (2, 3), dq_nm=0.1)
    assert maps["valid"].ravel().tolist() == [True, False, False, True, True, True]
    assert np.isnan(maps["d1_A"].ravel()[[1, 2]]).all()
    want = {"g1_px": 30 / 1.01, "g2_px": 40 / 0.98, "d1_A": 10 * 1.01 / 3, "d2_A": 10 * 0.98 / 4, "dd1_pct": 1,
            "dd2_pct": -2, "angle_deg": 71}
    for key, value in want.items():
        assert maps[key][1, 2] == pytest.approx(value, rel=1e-6), key
    assert maps["d2_A"][0, 0] == pytest.approx(2.5) and maps["angle_deg"][0, 0] == pytest.approx(70)


@pytest.mark.parametrize("length", [7.0, 9.0])
def test_reference_of_a_short_lattice(length):
    """The first-order spots are found also when they are close to the direct beam."""
    rows, cols = np.indices((96, 96))
    image = np.zeros((96, 96))
    for h in range(-3, 4):
        for k in range(-3, 4):
            r, c = 48 + length * (0.8 * h - 0.6 * k), 48 + length * (0.6 * h + 0.8 * k)
            image += (1000 if h == k == 0 else 300) * np.exp(-((rows - r) ** 2 + (cols - c) ** 2) / 2)
    _, G, _ = reference_lattice(image)
    assert np.linalg.norm(G, axis=1) == pytest.approx([length, length], rel=0.03)
