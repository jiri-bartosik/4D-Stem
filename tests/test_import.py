"""Reading mrc files: FEI1/FEI2 extended header, mean pattern, damaged files."""

import os
import struct

import mrcfile
import numpy as np
import pytest

from strain4d.io import load4dmrc

SIZE = {b"FEI1": 768, b"FEI2": 888}  # bytes of one extended-header record
SIDE = 4  # scan points along one side


def header_record(exttyp, area=(0, 0, SIDE, SIDE), pixel=(1.724e8, 1.724e8)):
    record = bytearray(SIZE[exttyp])
    struct.pack_into("<i", record, 0, SIZE[exttyp])
    struct.pack_into("<d", record, 84, 300e3)  # V
    struct.pack_into("<dd", record, 156, *pixel)  # 1/m
    if exttyp == b"FEI2":
        struct.pack_into("<d", record, 301, 0.26)  # camera length, m
        struct.pack_into("<4i", record, 587, *area)
        struct.pack_into("<dd", record, 603, 44e-9, 44e-9)  # field of view, m
        struct.pack_into("<d", record, 768, np.pi / 2)  # scan rotation
    return bytes(record)


def write_mrc(path, exttyp=None, record=b"", n_frames=SIDE**2):
    data = np.random.default_rng(6).integers(-50, 500, (n_frames, 8, 10), dtype=np.int16)
    with mrcfile.new(path) as f:
        f.set_data(data)
        if record:
            f.set_extended_header(np.frombuffer(record * n_frames, dtype="V1"))
        if exttyp:
            f.header.exttyp = exttyp
    return data


def test_fei2_header(tmp_path):
    data = write_mrc(tmp_path / "scan.mrc", b"FEI2", header_record(b"FEI2"))
    with load4dmrc(tmp_path / "scan.mrc") as scan:
        assert isinstance(scan.data, np.memmap) and np.array_equal(scan.data, data)
        assert scan.shape == data.shape and scan.n_frames == 16 and scan.scan_shape == (SIDE, SIDE)
        cal = scan.calibration()
    assert cal == pytest.approx({"voltage_kV": 300.0, "dq_nm": 0.1724, "scan_step_nm": 11.0,
                                 "scan_rotation_deg": 90.0, "camera_length_mm": 260.0})


def test_fei2_part_of_the_field(tmp_path):
    """The scan step is only given when the scanned area is the whole square field."""
    write_mrc(tmp_path / "scan.mrc", b"FEI2", header_record(b"FEI2", area=(2, 0, 6, 4)))
    with load4dmrc(tmp_path / "scan.mrc") as scan:
        cal = scan.calibration()
    assert cal["scan_step_nm"] is None and cal["scan_rotation_deg"] is None
    assert cal["camera_length_mm"] == pytest.approx(260.0)


def test_fei1_header(tmp_path):
    write_mrc(tmp_path / "scan.mrc", b"FEI1", header_record(b"FEI1"))
    with load4dmrc(tmp_path / "scan.mrc") as scan:
        cal = scan.calibration()
    assert cal["voltage_kV"] == pytest.approx(300.0) and cal["dq_nm"] == pytest.approx(0.1724)
    assert cal["scan_step_nm"] is cal["scan_rotation_deg"] is cal["camera_length_mm"] is None


@pytest.mark.parametrize(("exttyp", "record", "message"), [
    (None, b"", "No FEI extended header"),
    (b"FEI1", b"", "only 0 bytes"),
    (b"FEI1", header_record(b"FEI1", pixel=(1.7e8, 2.0e8)), "Unexpected pixel size"),
], ids=["no header", "empty header", "pixel not square"])
def test_unusable_header(tmp_path, exttyp, record, message):
    write_mrc(tmp_path / "scan.mrc", exttyp, record)
    with load4dmrc(tmp_path / "scan.mrc") as scan, pytest.raises(ValueError, match=message):
        scan.calibration()


def test_mean_and_chunks(tmp_path):
    data = write_mrc(tmp_path / "scan.mrc", n_frames=15)
    with load4dmrc(tmp_path / "scan.mrc") as scan:
        assert list(scan.chunks(6)) == [(0, 6), (6, 12), (12, 15)]
        assert np.allclose(scan.mean(chunk=4), data.mean(axis=0))
        assert np.allclose(scan.mean(step=3, chunk=2), data[::3].mean(axis=0))
        with pytest.raises(ValueError, match="not a square scan"):
            _ = scan.scan_shape


def test_unreadable_files(tmp_path):
    with pytest.raises(ValueError, match="Unsupported"):
        load4dmrc(tmp_path / "scan.tif")
    write_mrc(tmp_path / "cut.mrc")
    os.truncate(tmp_path / "cut.mrc", 1024 + 100)
    with pytest.warns(RuntimeWarning), pytest.raises(ValueError, match="truncated"):
        load4dmrc(tmp_path / "cut.mrc")
