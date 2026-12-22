"""Saving results and loading them only when they belong to the present run."""

import numpy as np
import pytest

from strain4d.detect import load_matching_result, load_result, process, save_result
from synthetic import G_REF, ORIGIN, as_memmap, synthetic_frames

N = 6


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    return as_memmap(tmp_path_factory.mktemp("scan") / "0001 scan.raw", synthetic_frames(np.random.default_rng(8), N))


@pytest.fixture(scope="module")
def result(data):
    return process(data, ORIGIN, G_REF, n_jobs=1, progress=False, snr=7.0)


@pytest.fixture
def path(tmp_path, result):
    save_result(tmp_path / "0001_lattice.npz", result)
    return tmp_path / "0001_lattice.npz"


def test_round_trip(tmp_path, result):
    save_result(tmp_path / "new folder" / "saved", result)  # numpy adds .npz by itself
    loaded = load_result(tmp_path / "new folder" / "saved")
    assert loaded.keys() == result.keys()
    for key, value in result.items():
        assert np.array_equal(loaded[key], value, equal_nan=isinstance(value, np.ndarray)), key


def test_match(path, data, result, capsys):
    # parameters left out count as their defaults, and equal numbers match whatever their type
    for params in ({"snr": 7.0}, {"snr": 7, "tol": 3.0, "min_distance": np.int64(4), "bf_radius": 4}):
        saved = load_matching_result(path, data, ORIGIN, G_REF, **params)
        assert np.array_equal(saved["G"], result["G"], equal_nan=True)
    assert load_matching_result(path, data, ORIGIN + 1e-6, G_REF, snr=7.0) is not None
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(("args", "params", "reason"), [
    ((ORIGIN + 0.01, G_REF), {"snr": 7.0}, "starting lattice"),
    ((ORIGIN, -G_REF), {"snr": 7.0}, "starting lattice"),  # equivalent axes, but other (h, k)
    ((ORIGIN, G_REF), {}, "snr 7.0, now 6.0"),
    ((ORIGIN, G_REF), {"snr": None}, "snr 7.0, now None"),
    ((ORIGIN, G_REF), {"snr": 7.0, "tol": 2.0}, "tol 3.0, now 2.0"),
    ((ORIGIN, G_REF), {"snr": 7.0, "bf_radius": 6}, "bf_radius 4, now 6"),
], ids=["origin", "axes", "default", "none", "tol", "bf_radius"])
def test_other_settings(path, data, capsys, args, params, reason):
    assert load_matching_result(path, data, *args, **params) is None
    assert reason in capsys.readouterr().out


def test_other_data(path, data, capsys):
    """The same first four characters of the name are not enough."""
    other = as_memmap(path.parent / "0001 another scan.raw", np.asarray(data))
    assert load_matching_result(path, other, ORIGIN, G_REF, snr=7.0) is None
    assert "0001 another scan.raw" in capsys.readouterr().out
    assert load_matching_result(path, data[:4], ORIGIN, G_REF, snr=7.0) is None
    assert "the scan has 4" in capsys.readouterr().out


def test_other_part_of_the_file(tmp_path, data, capsys):
    """Two slices of equal length are different data."""
    result = process(data[:3], ORIGIN, G_REF, n_jobs=1, progress=False)
    save_result(tmp_path / "part.npz", result)
    assert load_matching_result(tmp_path / "part.npz", data[:3], ORIGIN, G_REF) is not None
    assert load_matching_result(tmp_path / "part.npz", data[3:], ORIGIN, G_REF) is None
    assert "another part" in capsys.readouterr().out


def test_incomplete_or_unreadable_file(tmp_path, data, result, capsys):
    trial = process(data, ORIGIN, G_REF, indices=[0, 2], n_jobs=1, progress=False)
    save_result(tmp_path / "trial.npz", trial)
    save_result(tmp_path / "bare.npz", {k: v for k, v in result.items() if k != "start_G"})
    (tmp_path / "broken.npz").write_bytes((tmp_path / "trial.npz").read_bytes()[:500])
    for name, reason in (("trial", "2 of 6 frames"), ("bare", "start_G"), ("broken", "cannot be read"),
                         ("missing", "no such file")):
        assert load_matching_result(tmp_path / f"{name}.npz", data, ORIGIN, G_REF) is None
        assert reason in capsys.readouterr().out


def test_unknown_parameter(path, data):
    with pytest.raises(TypeError, match="threshold"):
        load_matching_result(path, data, ORIGIN, G_REF, threshold=5.0)
