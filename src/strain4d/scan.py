"""One call from a scan to maps: analyze()."""

import multiprocessing
import os
import tempfile
import warnings
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from .analysis import grain_table, segment_grains, uncertainty_maps
from .detect import (
    PROCESS_DEFAULTS,
    _check_params,
    is_mapped,
    load_matching_result,
    measure,
    process,
    reference_lattice,
    save_result,
)
from .io import load4dmrc


@dataclass(frozen=True, repr=False, eq=False)
class StrainResult:
    """What analyze() returns. The maps are read like a dict: scan["e11_pct"], list(scan), dict(scan).

    maps          : dict of scan-shaped arrays, see detect.measure()
    G_ref         : lattice that strain and rotation are relative to (rows g1, g2; detector pixels)
    result        : fitted lattice and spots of every pattern, see detect.process()
    scan_shape    : (rows, cols) of the scan
    origin, G     : direct beam and lattice the fit started from, detector pixels
    dq_nm         : detector pixel in nm^-1, None if unknown
    scan_step_nm  : distance of neighbouring scan points, None if unknown
    calibration   : everything read from the header of an .mrc file, else {}
    """

    maps: dict
    G_ref: np.ndarray
    result: dict
    scan_shape: tuple[int, int]
    origin: np.ndarray
    G: np.ndarray
    dq_nm: float | None = None
    scan_step_nm: float | None = None
    calibration: dict = field(default_factory=dict)

    def __getitem__(self, key):
        if key not in self.maps:
            raise KeyError(f"no map named {key!r}; there are: {', '.join(self.maps)}")
        return self.maps[key]

    def __contains__(self, key):
        return key in self.maps

    def __iter__(self):
        return iter(self.maps)

    def __len__(self):
        return len(self.maps)

    def keys(self):
        return self.maps.keys()

    def __repr__(self):
        rows, cols = self.scan_shape
        return f"<StrainResult {rows} x {cols} points, {self.maps['valid'].mean():.1%} valid>"

    def measure(self, ref_mask=None, min_peaks=4, max_resid=0.6):
        """The same scan with another reference region or quality cut, as a new StrainResult.

        ref_mask is a scan-shaped mask of the region strain is relative to, e.g. labels == 1.
        """
        maps = measure(self.result, self.scan_shape, self.dq_nm, ref_mask, min_peaks, max_resid)
        return replace(self, G_ref=maps.pop("G_ref"), maps=maps)

    def grains(self, min_size=100, **kw):
        """(labels, table): grain number of every point (0 = none) and a list of dicts, one per grain.

        min_size is the smallest grain in scan points; lower it for small scans. The other options are
        those of analysis.segment_grains(), the columns those of analysis.grain_table().
        """
        labels, _ = segment_grains(self.maps["rot_deg"], self.maps["valid"], min_size=min_size, **kw)
        if labels.max() == 0:
            warnings.warn(f"No grain has {min_size} points or more; try a smaller min_size.", stacklevel=2)
        return labels, grain_table(labels, self.maps, self.scan_step_nm)

    def uncertainty(self, **kw):
        """Standard error of every scan point, see analysis.uncertainty_maps()."""
        return uncertainty_maps(self.result, self.scan_shape, **kw)


@contextmanager
def _as_mapped(array):
    """The array as a contiguous part of a file, which is what process() hands to its worker processes.

    Anything else is written to a temporary file, block by block so that a cut-out of a large file is
    not loaded whole.
    """
    if is_mapped(array) and array.flags.c_contiguous:
        yield array
        return
    with tempfile.TemporaryDirectory(prefix="strain4d_", ignore_cleanup_errors=True) as folder:
        path = os.path.join(folder, "scan.raw")
        step = 1 if array.ndim == 4 else 256
        with open(path, "wb") as f:  # plain writing: a full disk raises OSError, through a memmap it would kill Python
            for i in range(0, len(array), step):
                f.write(np.ascontiguousarray(array[i : i + step]))
        data = np.memmap(path, dtype=array.dtype, mode="r", shape=array.shape)
        try:
            yield data
        finally:
            del data  # Windows cannot delete a file that is still mapped


def _mean_pattern(data):
    # mean of about 4000 patterns, block by block; missing values (NaN) are left out
    step = max(1, len(data) // 4096)
    total = np.zeros(data.shape[1:])
    count = np.zeros(data.shape[1:], dtype=np.int64)
    for i in range(0, len(data), 256 * step):
        block = data[i : i + 256 * step : step]
        if block.dtype.kind == "f":
            good = np.isfinite(block)
            count += good.sum(axis=0)
            block = np.where(good, block, 0)
        else:
            count += len(block)
        total += block.sum(axis=0, dtype=np.float64)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def _check_cache(path):
    # before the long computation: never replace a file that is not one of ours
    path = Path(path)
    if path.suffix != ".npz" or path.is_dir():
        raise ValueError(f"cache must be the name of an .npz file, not {str(path)!r}.")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size:
        try:
            with np.load(path) as f:
                ours = "start_G" in f.files
        except Exception:
            ours = False
        if not ours:
            raise ValueError(f"{str(path)!r} was not written by strain4d; choose another file for the cache.")
    return path


def _check_start(start, frame_shape):
    if len(start) != 2:
        raise ValueError(f"start must be (origin, G), as in reference_lattice(...)[:2], not {len(start)} values.")
    origin, G = (np.asarray(x, dtype=np.float64) for x in start)
    if origin.shape != (2,) or G.shape != (2, 2):
        raise ValueError(f"start must be (origin, G) of shapes (2,) and (2, 2), not {origin.shape} and {G.shape}.")
    if not (np.isfinite(origin).all() and np.isfinite(G).all() and abs(np.linalg.det(G)) > 1e-6):
        raise ValueError("start holds no lattice: g1 and g2 must be finite and not parallel.")
    if not ((origin >= 0) & (origin < frame_shape)).all():
        raise ValueError(f"The origin {origin.tolist()} in start lies outside the detector {tuple(frame_shape)}.")
    return origin, G


def _scan_shape(array, scan_shape):
    if array.ndim not in (3, 4):
        raise ValueError(f"A scan has 3 or 4 dimensions (frames, rows, cols), not {array.ndim}.")
    n = array.shape[0] if array.ndim == 3 else array.shape[0] * array.shape[1]
    if n == 0:
        raise ValueError("The scan has no frames.")
    if scan_shape is None:
        side = round(n**0.5)
        scan_shape = array.shape[:2] if array.ndim == 4 else (side, side)
    scan_shape = tuple(int(x) for x in np.atleast_1d(scan_shape))
    if len(scan_shape) != 2 or min(scan_shape) < 1 or scan_shape[0] * scan_shape[1] != n:
        raise ValueError(f"scan_shape {scan_shape} does not match {n} frames; pass scan_shape=(rows, cols).")
    if array.ndim == 4 and scan_shape != array.shape[:2]:
        raise ValueError(f"scan_shape {scan_shape} contradicts the shape of the array, {array.shape}.")
    return scan_shape


def analyze(source, scan_shape=None, dq_nm=None, scan_step_nm=None, *, cache=None, ref_mask=None, min_peaks=4,
            max_resid=0.6, start=None, bf_radius=4, n_jobs=None, backend="cpu", progress=False, **params):
    """Strain, rotation and spacing maps of a scan.

    source      : path of an .mrc file, path of an .npy file, an open load4dmrc, or an array of shape
                  (frames, rows, cols) or (scan rows, scan cols, rows, cols). Files are memory-mapped, never
                  loaded whole. An array that is not simply a part of a file is first written to a
                  temporary file of the same size (in the folder TMPDIR points to).
    scan_shape  : (rows, cols) of the scan; by default from a 4D array, otherwise a square scan is assumed.
    dq_nm       : size of a detector pixel, nm^-1; by default from the .mrc header, else unknown (then
                  there are no d1_A and d2_A).
    scan_step_nm: distance of neighbouring scan points; by default from the .mrc header, else unknown.
    cache       : .npz file that keeps the fitted lattices. It is used if it was made from the same data
                  with the same settings, otherwise it is replaced (see detect.load_matching_result for
                  what is compared). Only for data in a file, not for an array in memory.
    ref_mask    : scan-shaped mask of the region strain is relative to; default the median of the whole scan.
    min_peaks, max_resid : quality cut: fewest spots and largest misfit (px) of a point that is kept.
    start       : (origin, G) to start the fit from; default reference_lattice() of the mean pattern.
    bf_radius, n_jobs, backend : see detect.process(). With more than one process the code of a script
                  must be under `if __name__ == "__main__":`.
    progress    : print the progress, and why a cache was not used.
    params      : detection parameters, see detect.PROCESS_DEFAULTS.

    Returns a StrainResult.
    """
    if getattr(multiprocessing.current_process(), "_inheriting", False):
        # a worker process is importing a script without the guard; stop before it copies the data again
        raise RuntimeError('Put the call of analyze() under `if __name__ == "__main__":`, or use n_jobs=1.')
    _check_params(params)
    for name, value in (("dq_nm", dq_nm), ("scan_step_nm", scan_step_nm)):
        if value is not None and not value > 0:
            raise ValueError(f"{name} must be positive, not {value}.")
    if min_peaks < PROCESS_DEFAULTS["min_peaks"]:
        params["min_peaks"] = min_peaks  # otherwise the fit would already have left these points out

    calibration, opened = {}, None
    try:
        if isinstance(source, (str, os.PathLike)) and Path(source).suffix.lower() == ".npy":
            array = np.load(source, mmap_mode="r")
        elif isinstance(source, (str, os.PathLike, load4dmrc)):
            mrc = source
            if isinstance(source, load4dmrc) and source._handle is None:
                raise ValueError("This load4dmrc has been closed; open the file again.")
            if not isinstance(source, load4dmrc):
                mrc = opened = load4dmrc(source)
            array = mrc.data
            try:
                calibration = mrc.calibration()
            except ValueError:  # without the FEI header the scan is still usable, in pixels
                pass
        else:
            array = source if isinstance(source, np.ndarray) else np.asarray(source)
        if np.ma.isMaskedArray(array):
            raise TypeError("Masked arrays are not supported; fill the masked values first, for example with NaN.")
        if array.dtype.kind not in "iuf":
            raise TypeError(f"The scan must hold real numbers, not {array.dtype}.")
        scan_shape = _scan_shape(array, scan_shape)
        if ref_mask is not None and np.shape(ref_mask) != scan_shape:
            raise ValueError(f"ref_mask has shape {np.shape(ref_mask)}, the scan {scan_shape}.")
        if ref_mask is not None and not np.any(ref_mask):
            raise ValueError("ref_mask selects no scan point.")
        if cache is not None:
            if not (is_mapped(array) and array.flags.c_contiguous):
                raise ValueError("cache works only for data in a file, stored in C order; save the array with "
                                 "np.save(path, np.ascontiguousarray(array)) and pass the path.")
            cache = _check_cache(cache)
        dq_nm = dq_nm if dq_nm is not None else calibration.get("dq_nm")
        scan_step_nm = scan_step_nm if scan_step_nm is not None else calibration.get("scan_step_nm")

        with _as_mapped(array) as data:
            data = data.reshape(-1, *data.shape[-2:])
            if start is None:
                start = reference_lattice(_mean_pattern(data))[:2]
            origin, G = _check_start(start, data.shape[1:])

            settings = {"bf_radius": bf_radius, **params}
            result = None
            if cache is not None:
                result = load_matching_result(cache, data, origin, G, verbose=progress, **settings)
                if result is not None and "peaks" not in result:
                    result = None
            if result is None:
                if cache is not None and not os.access(cache if cache.exists() else cache.parent, os.W_OK):
                    raise PermissionError(f"The cache file {str(cache)!r} cannot be written.")
                result = process(data, origin, G, n_jobs=n_jobs, backend=backend, progress=progress, **settings)
                if cache is not None:
                    try:
                        save_result(cache, result)
                    except OSError as exc:  # a full disk must not cost the finished computation
                        warnings.warn(f"The cache {str(cache)!r} was not saved: {exc}", stacklevel=2)
            del data
        maps = measure(result, scan_shape, dq_nm, ref_mask, min_peaks, max_resid)
        return StrainResult(
            G_ref=maps.pop("G_ref"), maps=maps, result=result, scan_shape=scan_shape, origin=origin, G=G,
            dq_nm=dq_nm, scan_step_nm=scan_step_nm, calibration=calibration,
        )
    finally:
        if opened is not None:
            opened.close()
