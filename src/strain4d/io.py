import struct
from pathlib import Path

import mrcfile
import numpy as np


class load4dmrc:
    """4D-STEM mrc loader, memory-mapped. Data shape: (frame, detector row, detector column).

    The file is never read as a whole: `data` is a memmap and every helper
    below walks it in blocks of at most `chunk` frames.
    """

    def __init__(self, filename: str | Path, permissive: bool = True) -> None:
        filename = str(filename)
        suffix = Path(filename).suffix.lower()
        if suffix != ".mrc":
            raise ValueError(f"Unsupported file format: {suffix}")
        self.filename = filename
        self._handle = mrcfile.mmap(filename, permissive=permissive)
        self.data = self._handle.data
        if self.data is None or self.data.ndim != 3:
            # in permissive mode mrcfile only warns when the data block cannot be mapped
            found = "no readable data block (is the file truncated?)" if self.data is None else (
                f"data of shape {self.data.shape}, not a stack of frames")
            self.close()
            raise ValueError(f"{filename}: {found}")

    @property
    def shape(self):
        return self.data.shape

    @property
    def n_frames(self) -> int:
        return int(self.data.shape[0])

    @property
    def scan_shape(self) -> tuple[int, int]:
        """(rows, cols) of the scan, assuming a square raster."""
        n = self.n_frames
        side = int(round(n**0.5))
        if side * side != n:
            raise ValueError(f"{n} frames is not a square scan; pass scan_shape yourself.")
        return side, side

    def info(self) -> None:
        """Print the shape and the pixel type."""
        print(f"shape: {self.data.shape}, dtype: {self.data.dtype}")

    def calibration(self) -> dict:
        """Read the calibration and the scan geometry from the FEI extended header.

        Returns a dict:
          voltage_kV         acceleration voltage
          dq_nm              size of one detector pixel in reciprocal space, nm^-1
                             per pixel (so d[nm] = 1 / (|g|_px * dq_nm)); nominal
                             camera length times pixel size, not an independent
                             calibration
          scan_step_nm       distance between neighbouring scan points (field of
                             view of the scan / number of points)
          scan_rotation_deg  scan rotation set at the microscope. Maps are always
                             in the axes of their own scan, so two scans taken
                             with different rotations are turned against each
                             other by the difference.
          camera_length_mm   nominal camera length
        The last three are None when the header does not hold them (FEI1, or a
        scan that is not the full square field).
        """
        exttyp = bytes(self._handle.header.exttyp)
        if exttyp not in (b"FEI1", b"FEI2"):
            raise ValueError(f"No FEI extended header (exttyp={exttyp!r}).")
        # first per-frame record only; HT at byte 84, pixel size X/Y at 156/164
        record = np.asarray(self._handle.extended_header[:172]).tobytes()
        if len(record) < 172:
            raise ValueError(f"FEI extended header is only {len(record)} bytes long.")
        (voltage,) = struct.unpack_from("<d", record, 84)
        px, py = struct.unpack_from("<dd", record, 156)
        if not (px > 0 and np.isclose(px, py, rtol=1e-3)):
            raise ValueError(f"Unexpected pixel size in header: {px}, {py}")
        out = {"voltage_kV": voltage / 1e3, "dq_nm": px * 1e-9,
               "scan_step_nm": None, "scan_rotation_deg": None, "camera_length_mm": None}

        # FEI2 only: camera length at byte 301, scanned area (left, top, right, bottom) at 587,
        # full field of view X/Y at 603/611 (m), scan rotation at 768 (rad)
        (size,) = struct.unpack_from("<i", record, 0)
        if exttyp == b"FEI2" and size >= 776:
            record = np.asarray(self._handle.extended_header[:776]).tobytes()
            (camera,) = struct.unpack_from("<d", record, 301)
            left, top, right, bottom = struct.unpack_from("<4i", record, 587)
            fov_x, fov_y = struct.unpack_from("<dd", record, 603)
            (rotation,) = struct.unpack_from("<d", record, 768)
            if camera > 0:
                out["camera_length_mm"] = camera * 1e3
            full_square = (left, top) == (0, 0) and right == bottom and right * bottom == self.n_frames
            if full_square and fov_x > 0 and np.isclose(fov_x, fov_y, rtol=1e-3):
                out["scan_step_nm"] = fov_x * 1e9 / right
                out["scan_rotation_deg"] = float(np.degrees(rotation))
        return out

    def chunks(self, chunk: int = 1024):
        """Yield (start, stop) frame ranges covering the whole scan."""
        n = self.n_frames
        for i0 in range(0, n, chunk):
            yield i0, min(i0 + chunk, n)

    def mean(self, step: int = 1, chunk: int = 1024):
        """Mean diffraction pattern, accumulated block by block.

        step > 1 uses only every step-th frame (step=16 reads 1/16 of the file
        and is plenty for finding the reference lattice).
        """
        acc = np.zeros(self.data.shape[1:], dtype=np.float64)
        count = 0
        for i0, i1 in self.chunks(chunk * step):
            block = self.data[i0:i1:step]
            acc += block.sum(axis=0, dtype=np.float64)
            count += block.shape[0]
        return acc / count

    def close(self) -> None:
        """Close the file. Arrays that were cut out of `data` without copying must not be used afterwards."""
        if self._handle is not None:
            self._handle.close()
            self._handle = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
