"""TIFF export: write, read back, compare."""

import numpy as np
import pytest

from strain4d.analysis import export_tiff

tifffile = pytest.importorskip("tifffile")


@pytest.fixture
def maps():
    rng = np.random.default_rng(5)
    maps = {name: rng.normal(0, 1, (12, 17)) for name in ("e11_pct", "rot_deg", "bf")}
    maps["e11_pct"][3, 4] = np.nan
    return maps


def test_round_trip(tmp_path, maps):
    keys = ["rot_deg", "e11_pct"]
    path = export_tiff(tmp_path / "maps.tif", maps, keys, scan_step_nm=12.5)
    assert path == tmp_path / "maps.tif"
    with tifffile.TiffFile(path) as f:
        stack, meta, page = f.asarray(), f.imagej_metadata, f.pages[0]
        pixels, length = page.tags["XResolution"].value
    assert stack.dtype == np.float32 and stack.shape == (2, 12, 17)
    for layer, key in zip(stack, keys, strict=True):
        assert np.array_equal(layer, maps[key].astype(np.float32), equal_nan=True), key
    assert meta["Labels"] == keys and meta["unit"] == "nm" and "Info" not in meta
    assert length / pixels == pytest.approx(12.5)


def test_corrected_values_are_marked(tmp_path, maps):
    note = "detector distortion removed: ±0.40 % along 20° from the row axis"
    plain = export_tiff(tmp_path / "maps.tif", maps, ["bf"])
    marked = export_tiff(tmp_path / "maps.tif", maps, ["bf"], note=note)
    assert plain.name == "maps.tif" and marked.name == "maps_undistorted.tif"
    with tifffile.TiffFile(marked) as f:
        assert f.imagej_metadata["Info"] == note
        assert np.array_equal(f.asarray(), maps["bf"].astype(np.float32))
