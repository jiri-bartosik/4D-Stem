"""The two small blocks of measured scans in data/sample/."""

from pathlib import Path

import numpy as np
import pytest

from strain4d.analysis import segment_grains
from strain4d.detect import measure, process, reference_lattice
from strain4d.io import load4dmrc

SAMPLES = Path(__file__).resolve().parent.parent / "data" / "sample"
# bytes of an FEI2 record that hold the calibration: size and version, voltage, pixel size, camera length,
# scanned area, field of view, scan rotation
CALIBRATION = ((0, 8), (84, 8), (156, 16), (301, 8), (587, 32), (768, 8))


@pytest.mark.parametrize(("name", "dq_nm", "step_nm", "rotation"), [
    ("measured_a", 0.17239, 11.1085, 0), ("measured_b", 0.21749, 15.82, 90)])
def test_measured_sample(name, dq_nm, step_nm, rotation):
    with load4dmrc(SAMPLES / f"{name}.mrc") as data:
        cal = data.calibration()
        assert cal["dq_nm"] == pytest.approx(dq_nm, abs=1e-5)
        assert cal["scan_step_nm"] == pytest.approx(step_nm, abs=1e-3)
        assert cal["scan_rotation_deg"] == pytest.approx(rotation)

        # the header holds the calibration and nothing else
        records = np.asarray(data._handle.extended_header).view(np.uint8).reshape(data.n_frames, -1).copy()
        for start, size in CALIBRATION:
            records[:, start : start + size] = 0
        assert not records.any()

        origin, G, _ = reference_lattice(data.mean())
        result = process(data.data, origin, G, n_jobs=1, progress=False)
        maps = measure(result, data.scan_shape, cal["dq_nm"])
    assert maps["valid"].mean() > 0.9
    assert np.nanmedian(maps["resid"]) < 0.4
    # two grains of clearly different orientation
    labels, _ = segment_grains(maps["rot_deg"], maps["valid"])
    sizes = np.bincount(labels[labels > 0])[1:]
    assert (sizes > 200).sum() >= 2, sizes
