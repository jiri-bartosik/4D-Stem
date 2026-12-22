"""analyze(): the same maps from every kind of input, and the cache."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import strain4d

SAMPLE = Path(__file__).resolve().parent.parent / "data" / "sample" / "sample_scan.mrc"
KEYS = ("e11_pct", "e22_pct", "e12_pct", "rot_deg", "valid")


@pytest.fixture(scope="module")
def scan():
    return strain4d.analyze(SAMPLE, n_jobs=1)


@pytest.fixture(scope="module")
def frames():
    with strain4d.load4dmrc(SAMPLE) as data:
        return np.array(data.data)


def same(a, b):
    return all(np.array_equal(a[key], b[key], equal_nan=True) for key in KEYS)


def test_file(scan):
    assert scan.scan_shape == (24, 24) and scan["valid"].mean() > 0.95 and "d1_A" in scan.maps
    assert scan.scan_step_nm == pytest.approx(10)
    labels, table = scan.grains()
    assert labels.shape == (24, 24) and len(table) == 3
    assert scan.uncertainty()["se_dd1_pct"].shape == (24, 24)
    left = np.zeros((24, 24), dtype=bool)
    left[:, :6] = True
    assert abs(np.nanmedian(scan.measure(ref_mask=left)["rot_deg"][left])) < 0.2


def test_arrays(scan, frames, tmp_path):
    flat = strain4d.analyze(frames, n_jobs=1)
    assert same(flat, scan) and flat.dq_nm is None and "d1_A" not in flat.maps
    assert same(strain4d.analyze(frames.reshape(24, 24, 128, 128), n_jobs=1), scan)
    np.save(tmp_path / "scan.npy", frames.reshape(24, 24, 128, 128))
    assert same(strain4d.analyze(tmp_path / "scan.npy", n_jobs=1), scan)


def test_scan_that_is_not_square(frames):
    part = strain4d.analyze(frames[:240], scan_shape=(10, 24), n_jobs=1)
    assert part["e11_pct"].shape == (10, 24)
    with pytest.raises(ValueError, match="scan_shape"):
        strain4d.analyze(frames[:240])


def test_cache(scan, frames, tmp_path, monkeypatch):
    cache = tmp_path / "lattices.npz"
    strain4d.analyze(SAMPLE, cache=cache, n_jobs=1)
    with monkeypatch.context() as m:
        m.setattr(strain4d.scan, "process", None)  # must not be needed
        assert same(strain4d.analyze(SAMPLE, cache=cache), scan)
    assert not same(strain4d.analyze(SAMPLE, cache=cache, snr=20.0, n_jobs=1), scan)
    with pytest.raises(ValueError, match="cache"):
        strain4d.analyze(frames, cache=cache)


def test_silent(capsys, scan, tmp_path):
    strain4d.analyze(SAMPLE, cache=tmp_path / "a.npz", n_jobs=1)
    assert capsys.readouterr().out == ""


@pytest.fixture(scope="module")
def mapped(frames, tmp_path_factory):
    path = tmp_path_factory.mktemp("npy") / "scan.npy"
    np.save(path, frames.reshape(24, 24, 128, 128))
    return np.load(path, mmap_mode="r")


@pytest.mark.parametrize("change", [
    lambda m: m.copy(), lambda m: m.astype("f4"), lambda m: m[3:15, 2:20], lambda m: m[::2, ::2], lambda m: m[::-1],
    lambda m: m.transpose(1, 0, 2, 3), lambda m: m[:, :, 4:124, 4:124], lambda m: m[5:15],
    lambda m: np.asfortranarray(m), lambda m: m.astype(">i4"),
], ids=["copy", "astype", "block", "strided", "reversed", "transposed", "detector", "rows", "fortran", "big endian"])
def test_arrays_made_from_a_memmap(mapped, change):
    """Whatever was done to a memory map, the maps are those of the plain array with the same values."""
    changed = change(mapped)
    want = np.array(changed).astype("i2")
    assert same(strain4d.analyze(changed, n_jobs=1), strain4d.analyze(want, n_jobs=1))


def test_changed_copy_on_write_map(mapped, scan):
    data = np.load(mapped.filename, mmap_mode="c")
    data[0, 0] = 0
    result = strain4d.analyze(data, n_jobs=1)
    assert not result["valid"][0, 0] and scan["valid"][0, 0]
    with pytest.raises(TypeError, match="mapped"):
        strain4d.process(data.reshape(-1, 128, 128), scan.origin, scan.G)


def test_cache_notices_other_data(frames, tmp_path):
    """The same name, size, mean pattern and start, but other frames."""
    path, cache = tmp_path / "scan.npy", tmp_path / "cache.npz"
    np.save(path, frames)
    strain4d.analyze(path, cache=cache, n_jobs=1)
    np.save(path, np.roll(frames, 40, axis=0))
    assert same(strain4d.analyze(path, cache=cache, n_jobs=1), strain4d.analyze(path, n_jobs=1))
    # one changed frame that is not among those compared: the time of the change gives it away
    start = strain4d.reference_lattice(frames.mean(axis=0))[:2]  # fixed, or its small change would do so too
    strain4d.analyze(path, cache=cache, start=start, n_jobs=1)
    other = np.roll(frames, 40, axis=0)
    other[1] = 0
    np.save(path, other)
    assert not strain4d.analyze(path, cache=cache, start=start, n_jobs=1)["valid"][0, 1]


def test_cache_protects_other_files(tmp_path):
    np.savez(tmp_path / "mine.npz", precious=np.arange(3))
    with pytest.raises(ValueError, match="not written by strain4d"):
        strain4d.analyze(SAMPLE, cache=tmp_path / "mine.npz", n_jobs=1)
    assert "precious" in np.load(tmp_path / "mine.npz")
    for name in ("maps.tif", "folder.npz"):
        (tmp_path / "folder.npz").mkdir(exist_ok=True)
        with pytest.raises(ValueError, match="npz file"):
            strain4d.analyze(SAMPLE, cache=tmp_path / name, n_jobs=1)


def test_contradicting_shapes(frames):
    data = frames[:240].reshape(10, 24, 128, 128)
    with pytest.raises(ValueError, match="contradicts"):
        strain4d.analyze(data, scan_shape=(24, 10))
    with pytest.raises(ValueError, match="ref_mask"):
        strain4d.analyze(data, ref_mask=np.ones((24, 10), dtype=bool))
    with pytest.raises(ValueError, match="no frames"):
        strain4d.analyze(frames[:0])
    for bad in (576, (-24, -24)):
        with pytest.raises(ValueError, match="scan_shape"):
            strain4d.analyze(frames, scan_shape=bad)


def test_unsuitable_values(frames):
    with pytest.raises(TypeError, match="real numbers"):
        strain4d.analyze(frames.astype(complex))
    with pytest.raises(TypeError, match="Masked"):
        strain4d.analyze(np.ma.masked_less(frames, 0))
    with pytest.raises(ValueError, match="dq_nm"):
        strain4d.analyze(frames, dq_nm=0)
    with pytest.raises(TypeError, match="peak_treshold"):
        strain4d.analyze(frames, peak_treshold=3)


def test_missing_frame(frames, scan):
    data = frames.astype("f4")
    data[5] = np.nan
    result = strain4d.analyze(data, n_jobs=1)
    assert not result["valid"].ravel()[5]
    assert result["valid"].sum() >= scan["valid"].sum() - 1


def test_min_peaks_below_the_default():
    source = SAMPLE.with_name("measured_b.mrc")
    four, three = (strain4d.analyze(source, n_jobs=1, min_peaks=n)["valid"].sum() for n in (4, 3))
    assert three > four


def test_result_object(scan):
    assert set(scan) == set(scan.keys()) == set(dict(scan)) and "e11_pct" in scan
    assert all(scan[key].shape == scan.scan_shape for key in scan)
    with pytest.raises(KeyError, match="e11_pct"):
        scan["e11"]
    labels, _ = scan.grains()
    other = scan.measure(ref_mask=labels == 1)
    assert abs(np.nanmedian(other["rot_deg"][labels == 1])) < 0.01
    assert "e12_pct" in other.grains()[1][0]
    with pytest.warns(UserWarning, match="min_size"):
        assert scan.grains(min_size=10_000)[1] == []
    with strain4d.load4dmrc(SAMPLE) as opened:
        assert same(strain4d.analyze(opened, n_jobs=1), scan)
        assert opened.shape == (576, 128, 128)  # still open


def test_leaves_opencv_alone(frames):
    import cv2

    before = cv2.getNumThreads()
    strain4d.analyze(frames, n_jobs=1)
    assert cv2.getNumThreads() == before


def test_script_without_a_guard(frames, tmp_path):
    """The user is told what to do, and no copy of the data is left behind."""
    np.save(tmp_path / "scan.npy", np.concatenate([frames[:64]] * 4))
    (tmp_path / "tmp").mkdir()
    script = tmp_path / "script.py"
    script.write_text("import numpy as np, strain4d\nstrain4d.analyze(np.load('scan.npy'), n_jobs=2)\n")
    run = subprocess.run([sys.executable, str(script)], cwd=tmp_path, capture_output=True, text=True, timeout=120,
                         env={**os.environ, "TMPDIR": str(tmp_path / "tmp")})
    assert run.returncode != 0 and "__main__" in run.stderr.strip().splitlines()[-1]
    assert not list((tmp_path / "tmp").iterdir())


def test_cache_never_replaces_other_content(tmp_path):
    np.savez(tmp_path / "objects.npz", names=np.array(["a", None], dtype=object))
    (tmp_path / "text.npz").write_text("notes")
    for name in ("objects.npz", "text.npz"):
        before = (tmp_path / name).read_bytes()
        with pytest.raises(ValueError, match="not written by strain4d"):
            strain4d.analyze(SAMPLE, cache=tmp_path / name, n_jobs=1)
        assert (tmp_path / name).read_bytes() == before


def test_damaged_cache_is_replaced(scan, tmp_path):
    cache = tmp_path / "cache.npz"
    strain4d.analyze(SAMPLE, cache=cache, n_jobs=1)
    size, content = cache.stat().st_size, bytearray(cache.read_bytes())
    content[size // 4 : size // 2] = bytes(size // 2 - size // 4)
    cache.write_bytes(content)
    assert same(strain4d.analyze(SAMPLE, cache=cache, n_jobs=1), scan)
    assert strain4d.load_result(cache)["n_frames"] == 576


def test_failed_save_keeps_result_and_old_cache(scan, tmp_path, monkeypatch):
    cache = tmp_path / "cache.npz"
    strain4d.analyze(SAMPLE, cache=cache, snr=20.0, n_jobs=1)
    before = cache.read_bytes()

    def full_disk(f, **arrays):
        f.write(b"part")
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(np, "savez_compressed", full_disk)
    with pytest.warns(UserWarning, match="No space left"):
        assert same(strain4d.analyze(SAMPLE, cache=cache, n_jobs=1), scan)
    assert cache.read_bytes() == before and list(tmp_path.iterdir()) == [cache]


def test_file_replaced_while_open(frames, tmp_path):
    path = tmp_path / "scan.npy"
    np.save(path, frames)
    data = np.load(path, mmap_mode="r")
    np.save(tmp_path / "new.npy", frames[::-1])
    os.replace(tmp_path / "new.npy", path)
    with pytest.raises(ValueError, match="replaced"):
        strain4d.analyze(data, n_jobs=1)


@pytest.mark.parametrize("missing", ["pixels", "columns"])
def test_missing_pixels_on_an_offset(frames, scan, missing):
    """NaN pixels are left out; they must not become deep holes in a detector with an offset."""
    data = frames.astype("f4") + 1000
    if missing == "pixels":
        data[np.random.default_rng(0).random(data.shape) < 0.005] = np.nan
    else:
        data[:, :, [40, 75, 101]] = np.nan
    result = strain4d.analyze(data, n_jobs=1)
    assert result["valid"].mean() > 0.99
    for key, limit in (("e11_pct", 0.12), ("e22_pct", 0.2), ("rot_deg", 0.08)):
        assert np.nanstd(result[key] - scan[key]) < limit, key


def test_start(frames, scan):
    origin, G = strain4d.reference_lattice(frames.mean(axis=0))[:2]
    turned = np.stack([G[1], -G[0]])  # the same lattice with the other vector called g1
    result = strain4d.analyze(frames, start=(origin, turned), n_jobs=1)
    assert np.allclose(result.G, turned)
    assert np.nanmedian(np.abs(result["e11_pct"] - scan["e22_pct"])) < 0.05
    for bad, message in (((origin, G, 0), "3 values"), ((G, origin), "shapes"), ((origin + 500, G), "outside"),
                         ((origin, G[[0, 0]]), "no lattice"), ((origin * np.nan, G), "no lattice")):
        with pytest.raises(ValueError, match=message):
            strain4d.analyze(frames, start=bad)


def test_settings_reach_the_result(scan, frames):
    """Each argument of analyze() and of StrainResult.measure() has its effect."""
    given = strain4d.analyze(SAMPLE, dq_nm=0.52, scan_step_nm=20, bf_radius=2, n_jobs=1)
    assert np.allclose(given["d1_A"], scan["d1_A"] / 2) and given.scan_step_nm == 20  # not those of the header
    assert np.nanmedian(given["bf"]) < 0.8 * np.nanmedian(scan["bf"])
    assert given.calibration["dq_nm"] == pytest.approx(0.26)
    assert given.grains()[1][0]["area_um2"] == pytest.approx(4 * scan.grains()[1][0]["area_um2"])

    corner = np.zeros((24, 24), dtype=bool)
    corner[:8, :6] = True
    for options in ({"max_resid": 0.12}, {"min_peaks": 14}, {"ref_mask": corner}):
        direct, later = strain4d.analyze(SAMPLE, n_jobs=1, **options), scan.measure(**options)
        assert same(direct, later) and not same(direct, scan), options
        assert "d1_A" in later
    strict = scan.measure(max_resid=0.12, min_peaks=14)
    assert np.array_equal(strict["valid"], (scan["resid"] <= 0.12) & (scan["n_peaks"] >= 14))
    with pytest.raises(ValueError, match="no scan point"):
        strain4d.analyze(frames, ref_mask=np.zeros((24, 24), dtype=bool))


def test_closed_file():
    data = strain4d.load4dmrc(SAMPLE)
    data.close()
    with pytest.raises(ValueError, match="closed"):
        strain4d.analyze(data)


def test_read_only_cache_is_used(scan, tmp_path):
    cache = tmp_path / "cache.npz"
    strain4d.analyze(SAMPLE, cache=cache, n_jobs=1)
    cache.chmod(0o444)
    assert same(strain4d.analyze(SAMPLE, cache=cache, n_jobs=1), scan)
