"""process() must handle or refuse unusual input, never quietly return something else."""

import numpy as np
import pytest

from strain4d.detect import analyze_frame, process
from synthetic import G_REF, ORIGIN, as_memmap, synthetic_frames

N = 12


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    return as_memmap(tmp_path_factory.mktemp("scan") / "scan.raw", synthetic_frames(np.random.default_rng(7), N))


def run(data, **kw):
    return process(data, ORIGIN, G_REF, n_jobs=1, progress=False, **kw)


@pytest.fixture(scope="module")
def full(data):
    return run(data)


def test_slice_of_the_mapping(data, full):
    """memmap.offset is not updated by slicing; the workers must still read the right frames."""
    part = run(data[5:9])
    assert part["n_frames"] == 4
    for key in ("origin", "G", "n_peaks", "i0"):
        assert np.array_equal(part[key], full[key][5:9], equal_nan=True), key


def test_unmappable_arrays(data):
    with pytest.raises(ValueError, match="contiguous"):
        run(data[::2])
    for array in (np.asarray(data), data + 1):
        with pytest.raises(TypeError, match="mapped from a file"):
            run(array)


def test_indices(data, full):
    mask = np.zeros(N, dtype=bool)
    mask[[3, 7]] = True
    part = run(data, indices=mask)
    assert part["indices"].tolist() == [3, 7]
    assert np.array_equal(part["G"], full["G"][[3, 7]], equal_nan=True)
    assert len(run(data, indices=[])["G"]) == 0
    with pytest.raises(ValueError, match="mask"):
        run(data, indices=mask[:5])
    for outside in ([N - 1, N], [-2, -1]):
        with pytest.raises(IndexError):
            run(data, indices=outside)


def test_parameters(data):
    with pytest.raises(TypeError, match="peak_treshold"):
        run(data, peak_treshold=100.0)
    with pytest.raises(TypeError, match="peak_treshold"):
        analyze_frame(data[0], ORIGIN, G_REF, peak_treshold=100.0)
    with pytest.raises(ValueError, match="min_distance"):
        run(data, min_distance=0)
    with pytest.raises(ValueError, match="backend"):
        run(data, backend="cuda")


def test_wrong_shape_or_index_type(tmp_path):
    data = as_memmap(tmp_path / "scan.raw", np.zeros((4, 64, 64), dtype=np.int16))
    with pytest.raises(ValueError, match="shape"):
        process(data[0], ORIGIN, G_REF, progress=False)
    with pytest.raises(TypeError, match="whole frame numbers"):
        process(data, ORIGIN, G_REF, indices=[1.9, 2.2], progress=False)
