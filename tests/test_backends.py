"""Every way of running process() must return the same numbers."""

from types import SimpleNamespace

import numpy as np
import pytest

from strain4d import detect
from strain4d.analysis import flag_outliers, index_peaks, neighbour_noise, reflection_maps, uncertainty_maps
from strain4d.detect import measure, process
from strain4d.detect_batch import _subtract_background
from strain4d.fit_batch import fit_lattice_flat
from synthetic import G_REF, N_REF, ORIGIN, SCAN, as_memmap, synthetic_frames

SUBSET = np.arange(0, SCAN[0] * SCAN[1], 3)  # non-contiguous frames
FIT_KEYS = ("origin", "G", "n_peaks", "resid", "i0", "peak_counts")


def assert_same(got, want, name, keys=(*FIT_KEYS, "peaks")):
    for key in keys:
        assert np.array_equal(got[key], want[key], equal_nan=True), (name, key)


@pytest.fixture(scope="module")
def scan(tmp_path_factory):
    """A synthetic scan with a few awkward frames, a way to process it, and the reference result."""
    frames = synthetic_frames(np.random.default_rng(2))
    # spots cut by the detector edge and flat-topped (saturated) spots take rarer code paths
    frames[5, 0:3, 100:103] = 300
    frames[6, 128:131, 253:256] = 300
    frames[7, 60:62, 60:62] = 500
    frames[8] = 0  # empty frame
    data = as_memmap(tmp_path_factory.mktemp("scan") / "synthetic.raw", frames)

    def run(**kw):
        return process(data, ORIGIN, G_REF, chunk=64, progress=False, **kw)

    return SimpleNamespace(run=run, ref=run(backend="reference", n_jobs=1))


@pytest.mark.parametrize("n_jobs", [1, 2])
def test_cpu(scan, n_jobs):
    assert (scan.ref["n_peaks"] > 0).mean() > 0.9
    assert_same(scan.run(backend="cpu", n_jobs=n_jobs), scan.ref, f"cpu, {n_jobs} process(es)")


def test_auto(scan):
    result = scan.run(backend="auto", n_jobs=1)
    assert result["backend"] == ("gpu" if detect._gpu_module() else "cpu")
    assert_same(result, scan.ref, "auto")


@pytest.mark.parametrize("backend", ["gpu", "auto"])
def test_gpu_code_path_on_numpy(scan, monkeypatch, backend):
    """The GPU code path with numpy standing in for cupy (same array code, no GPU needed)."""
    monkeypatch.setattr(detect, "_gpu_module", lambda: np)
    got = scan.run(backend=backend, n_jobs=1)
    # its blur equals OpenCV exactly only on processors with fused multiply-add, so positions get a tolerance
    assert_same(got, scan.ref, backend, ("n_peaks", "peak_counts"))
    for key in ("origin", "G", "resid", "peaks"):
        assert np.allclose(got[key], scan.ref[key], rtol=1e-5, atol=1e-3, equal_nan=True), (backend, key)
    assert np.allclose(got["i0"], scan.ref["i0"], rtol=1e-5)


def test_subset(scan):
    sub = scan.run(backend="cpu", n_jobs=1, indices=SUBSET)
    assert_same(sub, {key: scan.ref[key][SUBSET] for key in FIT_KEYS}, "subset", FIT_KEYS)
    assert "peaks" not in scan.run(backend="cpu", n_jobs=1, keep_peaks=False)
    partial = reflection_maps(sub, SCAN, [(0, 0)])[(0, 0)].ravel()
    assert np.isnan(partial[1]) and not np.isnan(partial[SUBSET]).any()


@pytest.mark.parametrize("params", [
    {"blur_sigma": 0}, {"snr": None}, {"min_distance": 6, "refine_radius": 2},
    {"blur_sigma": 1.7, "min_distance": 2, "refine_radius": 5, "min_peaks": 3, "tol": 1.5},
    {"peak_threshold": -50.0, "snr": None},  # so many candidates that the dense maximum search is used
], ids=str)
def test_other_parameters(scan, params):
    few = np.arange(12)
    want = scan.run(backend="reference", n_jobs=1, indices=few, **params)
    assert_same(scan.run(backend="cpu", n_jobs=1, indices=few, **params), want, params)


@pytest.mark.parametrize("dtype", [">i2", "uint16", "uint8", "int32", "float32"])
def test_other_pixel_types(tmp_path, dtype):
    frames = np.clip(synthetic_frames(np.random.default_rng(4), 6) + 20, 0, 255).astype(dtype)
    if dtype == "float32":
        frames[2, 50:55, 50:60] = np.nan
    data = as_memmap(tmp_path / "scan.raw", frames)
    want = process(data, ORIGIN, G_REF, n_jobs=1, progress=False, backend="reference")
    assert (want["n_peaks"] > 0).any()
    assert_same(process(data, ORIGIN, G_REF, n_jobs=1, progress=False), want, dtype)


def test_stored_spots(scan):
    """Every stored spot indexed, direct beam present wherever a lattice was fitted."""
    ref = scan.ref
    assert len(ref["peaks"]) == ref["peak_counts"].sum() and ref["peak_counts"][8] == 0
    _, ok, frame = index_peaks(ref)
    fitted = ref["n_peaks"] > 0
    assert ok[fitted[frame]].mean() > 0.99
    rmaps = reflection_maps(ref, SCAN, [(0, 0), (1, 0)])
    assert (rmaps[(0, 0)].ravel()[fitted] > 100).all()
    seen = (rmaps[(1, 0)].ravel()[fitted] > 0).mean()  # generated with probability 0.4
    assert 0.25 < seen < 0.55, seen


def test_uncertainty(scan):
    """Predicted standard errors against the actual scatter (errors here are pure noise)."""
    in_ref = (np.arange(SCAN[0] * SCAN[1]) < N_REF).reshape(SCAN)
    maps = measure(scan.ref, SCAN, ref_mask=in_ref)
    se = uncertainty_maps(scan.ref, SCAN)
    quiet = in_ref & maps["valid"]
    quiet.ravel()[[5, 6, 7, 8]] = False  # the frames tampered with above
    for key, se_key in (("e11_pct", "se_e11_pct"), ("e22_pct", "se_e22_pct"), ("rot_deg", "se_rot_deg")):
        actual, predicted = np.std(maps[key][quiet]), np.sqrt(np.mean(se[se_key][quiet] ** 2))
        assert 0.7 < predicted / actual < 1.4, (key, actual, predicted)
    assert abs(neighbour_noise(maps["e11_pct"][:, :7]) / np.std(maps["e11_pct"][quiet]) - 1) < 0.5
    spoiled = maps["e11_pct"].copy()
    spoiled[2, 3] += 5.0
    assert flag_outliers([spoiled])[2, 3] and flag_outliers([spoiled]).sum() <= 3


@pytest.mark.parametrize("angle", [60, 90, 120])
def test_uncertainty_of_an_oblique_lattice(angle):
    """The errors belong to the strain tensor also when g1 and g2 are not perpendicular."""
    rng, shape = np.random.default_rng(5), (64, 64)
    n = shape[0] * shape[1]
    t = np.radians(angle)
    G = 32 * np.array([[1, 0], [np.cos(t), np.sin(t)]])
    hk = np.mgrid[-2:3, -2:3].reshape(2, -1).T
    seen = (rng.random((n, 25)) < 0.6) | (hk == 0).all(axis=1)
    frame, node = np.nonzero(seen)
    height = np.where((hk[node] == 0).all(axis=1), 300, np.exp(rng.normal(3, 0.9, node.size)))
    order = np.lexsort((-height, frame))
    frame, node, height = frame[order], node[order], height[order]
    spots = 128 + hk[node] @ G + rng.normal(0, 0.2, (node.size, 2))
    origin, lattices, used, resid = fit_lattice_flat(spots, height, frame, n, [128, 128], G)
    result = dict(peaks=np.column_stack([spots, height]).astype(np.float32), peak_counts=seen.sum(axis=1), G=lattices,
                  origin=origin, n_peaks=used, resid=resid, i0=np.ones(n), indices=np.arange(n), n_frames=n)
    maps, se = measure(result, shape), uncertainty_maps(result, shape)
    for key in ("dd1_pct", "dd2_pct", "e11_pct", "e22_pct", "e12_pct", "rot_deg"):
        ratio = (maps[key] / se[f"se_{key}"])[maps["valid"]]
        assert 1.4826 * np.median(np.abs(ratio)) == pytest.approx(1.0, abs=0.08), key


def test_uncertainty_without_brightness_classes(scan):
    """Equally bright spots leave brightness classes empty; no fitted frame leaves no spots at all."""
    fitted = np.isfinite(scan.ref["G"]).all(axis=(1, 2)).reshape(SCAN)
    peaks = scan.ref["peaks"].copy()
    peaks[:, 2] = 100.0
    se = uncertainty_maps({**scan.ref, "peaks": peaks}, SCAN)["se_dd1_pct"]
    assert np.array_equal(np.isfinite(se), fitted)
    nothing = {**scan.ref, "G": np.full_like(scan.ref["G"], np.nan)}
    assert np.isnan(uncertainty_maps(nothing, SCAN)["se_dd1_pct"]).all()


def test_background_with_missing_pixels():
    """Row medians of the pixels that are there, the same in both implementations; missing pixels become 0."""
    rng = np.random.default_rng(3)
    block = rng.normal(500, 5, (3, 20, 31)).astype(np.float32)
    block[rng.random(block.shape) < 0.3] = np.nan
    block[1, 4], block[2, 5, 6] = np.nan, np.inf
    got = _subtract_background(block, np)
    assert np.array_equal(got, [detect.subtract_background(frame) for frame in block])
    there = np.isfinite(block)
    want = block - np.nanmedian(np.where(there, block, np.nan), axis=2, keepdims=True)
    assert np.allclose(got[there], want[there], atol=1e-3) and (got[~there] == 0).all()
