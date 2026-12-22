"""The synthetic sample scan: opens like a real one, and the whole pipeline recovers its known content.

Expected random error of one scan point: spots are placed with a 0.1 px jitter and the centroid adds about
as much from noise. Some 14 spots reaching orders +-2 of a 21 px lattice then determine the strain to about
0.15 % and the rotation to about 0.06 degrees; the true maps span 0.7 to 1.2 % and 6.6 degrees.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from strain4d.analysis import segment_grains, uncertainty_maps
from strain4d.detect import measure, process, reference_lattice
from strain4d.io import load4dmrc

DATA = Path(__file__).resolve().parents[1] / "data"
SCAN_FILE = DATA / "sample" / "sample_scan.mrc"
TRUTH_FILE = DATA / "sample" / "sample_truth.npz"
STRAIN = ("e11_pct", "e22_pct", "e12_pct")

spec = importlib.util.spec_from_file_location("make_sample", DATA / "make_sample.py")
make_sample = importlib.util.module_from_spec(spec)
spec.loader.exec_module(make_sample)


@pytest.fixture(scope="module")
def truth():
    with np.load(TRUTH_FILE) as f:
        return {key: f[key] for key in f.files}


@pytest.fixture(scope="module")
def pipeline():
    """(starting lattice, result, maps) of the committed scan, computed as for a real one."""
    with load4dmrc(SCAN_FILE) as scan:
        origin, G, _ = reference_lattice(scan.mean())
        result = process(scan.data, origin, G, n_jobs=1, progress=False)
        maps = measure(result, scan.scan_shape, scan.calibration()["dq_nm"])
    return G, result, maps


def test_opens_like_a_real_scan():
    assert SCAN_FILE.stat().st_size < 20e6  # it is committed to git
    with load4dmrc(SCAN_FILE) as scan:
        assert isinstance(scan.data, np.memmap)
        assert scan.data.dtype == np.int16
        assert scan.shape == (576, 128, 128)
        assert scan.scan_shape == (24, 24)
        calibration = scan.calibration()
    want = {"voltage_kV": 200.0, "dq_nm": 0.26, "scan_step_nm": 10.0, "scan_rotation_deg": 0.0,
            "camera_length_mm": 200.0}
    assert calibration == pytest.approx(want)


def test_truth_follows_the_definitions_of_measure(truth):
    """measure() on the true lattices returns the true maps: same axes, signs and scan-median reference."""
    n = truth["rot_deg"].size
    exact = {
        "indices": np.arange(n), "n_frames": n, "G": truth["G"].reshape(n, 2, 2),
        "n_peaks": np.full(n, 9), "resid": np.zeros(n), "i0": np.ones(n),
    }
    maps = measure(exact, truth["rot_deg"].shape)
    # measure() finds its reference in three iterations, which leaves about 1e-7 %
    np.testing.assert_allclose(maps["G_ref"], truth["G_ref"], rtol=0, atol=1e-6)
    for key in (*STRAIN, "rot_deg"):
        np.testing.assert_allclose(maps[key], truth[key], rtol=0, atol=1e-6, err_msg=key)


def test_lattice_is_found(pipeline, truth):
    start_G, result, maps = pipeline
    # the mean pattern blurs the three orientations together; it only has to be close enough to index every spot
    assert np.abs(start_G - truth["G_ref"]).max() < 0.5
    assert maps["valid"].mean() > 0.98
    # the diffuse scattering pulls the centroids towards the direct beam: about 0.1 % shorter vectors
    lengths = np.linalg.norm(maps["G_ref"], axis=1)
    np.testing.assert_allclose(lengths, np.linalg.norm(truth["G_ref"], axis=1), rtol=2e-3)
    miss = result["origin"].reshape(truth["origin"].shape) - truth["origin"]
    assert np.sqrt(np.nanmean(miss**2)) < 0.1  # px, the jitter of a single spot


def test_strain_and_rotation(pipeline, truth):
    _, result, maps = pipeline
    valid = maps["valid"]
    predicted = uncertainty_maps(result, valid.shape)
    # key: (standard error map, largest rms error, largest median error). The rms limits are 1.3 times the
    # expected errors. The median error of e11 and e22 is mostly a shift of the map's zero: noise moves the median
    # of their skewed distributions by up to 0.04 %, to which the sampling error of the median (0.01 %) adds.
    limits = {
        "e11_pct": ("se_e11_pct", 0.20, 0.07),
        "e22_pct": ("se_e22_pct", 0.20, 0.07),
        "e12_pct": ("se_e12_pct", 0.14, 0.03),
        "rot_deg": ("se_rot_deg", 0.08, 0.02),
    }
    for key, (se_key, max_rms, max_median) in limits.items():
        want, error = truth[key][valid], (maps[key] - truth[key])[valid]
        assert abs(np.median(error)) < max_median, key
        assert error.std() < max_rms, key
        # the errors are as large as the pipeline itself says they are
        assert error.std() == pytest.approx(np.sqrt(np.nanmean(predicted[se_key][valid] ** 2)), rel=0.2), key
        # right sign and scale; the slope itself has a statistical error of up to 0.03
        assert np.polyfit(want, maps[key][valid], 1)[0] == pytest.approx(1.0, abs=0.1), key


def test_grains(pipeline, truth):
    _, _, maps = pipeline
    labels, boundaries = segment_grains(maps["rot_deg"], maps["valid"])
    assert labels.max() == 3
    overlap = np.array([[np.sum((labels == a) & (truth["grains"] == b)) for b in (1, 2, 3)] for a in (1, 2, 3)])
    assert sorted(overlap.argmax(axis=1)) == [0, 1, 2]  # one label per grain
    # only points on a boundary may change sides, by the 3 x 3 median filter of segment_grains
    assert overlap.max(axis=1).sum() / labels.size > 0.98
    assert boundaries.any()


def test_generator_reproduces_the_committed_files(tmp_path, truth):
    scan_file, truth_file = make_sample.make_sample(tmp_path / "again_scan.mrc", block=100)
    offset = 1024 + 576 * make_sample.FEI2_RECORD
    assert scan_file.stat().st_size == SCAN_FILE.stat().st_size
    with open(scan_file, "rb") as new, open(SCAN_FILE, "rb") as old:
        assert new.read(offset) == old.read(offset)
    new, old = (np.fromfile(path, "<i2", offset=offset).astype(np.int32) for path in (scan_file, SCAN_FILE))
    # identical on one machine; another maths library may round a rare pixel the other way
    difference = np.abs(new - old)
    assert difference.max() <= 1
    assert np.count_nonzero(difference) < 1e-5 * difference.size
    with np.load(truth_file) as f:
        assert set(f.files) == set(truth)
        for key in f.files:
            np.testing.assert_allclose(f[key], truth[key], rtol=0, atol=1e-12, err_msg=key)


def test_other_sizes(tmp_path):
    """The geometry scales with the detector, the film with the scan."""
    path, _ = make_sample.make_sample(tmp_path / "small_scan.mrc", scan=6, detector=256, block=7)
    with load4dmrc(path) as scan:
        assert scan.shape == (36, 256, 256)
        assert scan.calibration()["dq_nm"] == pytest.approx(0.13)
        _, G, _ = reference_lattice(scan.mean())
    # few frames with missing spots: the mean pattern favours one grain or another (3.5 degrees of 42 px = 2.6 px)
    assert np.abs(G - make_sample.reference_lattice_true(256)).max() < 2.6
    with pytest.raises(ValueError, match="detector"):
        make_sample.make_sample(tmp_path / "tiny_scan.mrc", detector=64)
