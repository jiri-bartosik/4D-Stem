"""Bragg-spot detection, per-frame lattice fit and distance / strain maps for 4D-STEM.

Coordinates are always (row, col) in detector pixels. A lattice is an origin
(the direct beam) plus G, a (2, 2) array whose rows are the basis vectors
g1 and g2, so a spot with indices (h, k) sits at  origin + h*g1 + k*g2.
"""

import hashlib
import json
import mmap
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from functools import partial
from multiprocessing import get_context

import cv2
import numpy as np

# matplotlib is imported inside the plotting functions only: the worker
# processes of process() import this module too and never plot


# --------------------------------------------------------------------------
# spot detection
# --------------------------------------------------------------------------


def _percentile(values, pct):
    # nearest-rank percentile; much cheaper than np.percentile on small patches
    flat = np.ravel(values)
    k = int(round(pct / 100.0 * (flat.size - 1)))
    return float(np.partition(flat, k)[k])


def _centroid(image, row, col, radius, bg_pct=20.0):
    # intensity-weighted centroid refinement around (row, col)
    h, w = image.shape
    r0, r1 = max(0, row - radius), min(h, row + radius + 1)
    c0, c1 = max(0, col - radius), min(w, col + radius + 1)
    patch = image[r0:r1, c0:c1]
    if patch.size == 0:
        return float(row), float(col)

    weights = np.clip(patch.astype(np.float32) - _percentile(patch, bg_pct), 0, None)
    total = float(weights.sum())
    if total <= 0:
        return float(row), float(col)

    return (
        float(weights.sum(axis=1) @ np.arange(r0, r1, dtype=np.float32)) / total,
        float(weights.sum(axis=0) @ np.arange(c0, c1, dtype=np.float32)) / total,
    )


def subtract_background(frame):
    """Remove the per-frame offset and the detector's horizontal banding (row medians).

    Missing pixels (NaN or infinite) are left out of the medians and are 0 in
    the result, the level of the background.
    """
    raw = np.asarray(frame)
    if raw.dtype.kind in "iu" and raw.dtype.itemsize <= 2:
        # small integers: a stable (radix) sort gives the exact row medians fastest
        ordered = np.sort(raw, axis=1, kind="stable")
        n = raw.shape[1]
        median = 0.5 * (ordered[:, (n - 1) // 2].astype(np.float32) + ordered[:, n // 2])
        return raw.astype(np.float32) - median[:, None]
    img = raw.astype(np.float32)
    missing = ~np.isfinite(img)
    if not missing.any():
        return img - np.median(img, axis=1, keepdims=True)
    for row, bad in zip(img, missing, strict=True):
        if not bad.all():
            row -= np.median(row[~bad])
    img[missing] = 0
    return img


def _median(values):
    # np.median without its call overhead (values: 1-D copy, may be reordered)
    n = values.size
    lo, hi = (n - 1) // 2, n // 2
    values.partition((lo, hi))
    return 0.5 * (float(values[lo]) + float(values[hi]))


_KERNELS = {}


def _find_peaks(img, blur_sigma, min_distance, peak_threshold, refine_radius, snr):
    # img: clean float32 image (no NaNs). See detect() for the description.

    # 1) smooth to reduce pixel noise
    ksize = 2 * max(1, int(np.ceil(3 * blur_sigma))) + 1 if blur_sigma > 0 else 0
    sm = cv2.GaussianBlur(img, (ksize, ksize), blur_sigma) if ksize else img

    if snr is not None:
        sample = sm[::4, ::4].ravel()  # 1/16 of the pixels is plenty for a noise estimate
        noise = 1.4826 * _median(np.abs(sample - np.float32(_median(sample.copy()))))
        peak_threshold = max(float(peak_threshold), snr * noise)

    # 2) local maxima via dilation (non-maximum suppression)
    kernel = _KERNELS.get(min_distance)
    if kernel is None:
        kernel = _KERNELS[min_distance] = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * min_distance + 1,) * 2
        )
    dilated = cv2.dilate(sm, kernel)
    eps = 1e-6 * max(1.0, float(np.max(np.abs(sm))))
    mask = (sm >= dilated - eps) & (sm >= peak_threshold)

    b = min_distance
    mask[:b, :] = mask[-b:, :] = mask[:, :b] = mask[:, -b:] = False

    empty = np.empty((0, 3), dtype=np.float32)
    flat = np.flatnonzero(mask)
    if flat.size == 0:
        return empty, sm
    h, w = sm.shape
    rows, cols = np.divmod(flat, w)
    vals = sm[rows, cols]

    # 3) plateaus: where local-max pixels touch, keep only the strongest of each blob
    if flat.size > 1 and ((np.diff(flat) == 1).any() or np.isin(flat + w, flat).any()):
        _, labels = cv2.connectedComponents(mask.view(np.uint8), connectivity=4)
        lab = labels[rows, cols]
        order = np.lexsort((-vals, lab))  # by blob, brightest pixel first
        keep = order[np.r_[True, lab[order][1:] != lab[order][:-1]]]
        rows, cols, vals = rows[keep], cols[keep], vals[keep]

    n = rows.size
    min_prom = peak_threshold * 0.5
    bgr = max(2 * refine_radius + 1, min_distance + 1)
    out = np.empty((n, 3), dtype=np.float32)
    out[:, 2] = vals
    good = np.zeros(n, dtype=bool)

    # 4a) spots away from the detector edge: prominence test + centroid, all at once
    inner = (rows >= bgr) & (rows < h - bgr) & (cols >= bgr) & (cols < w - bgr)
    idx = np.flatnonzero(inner)
    if idx.size:
        r, c = rows[idx], cols[idx]
        off = np.arange(-bgr, bgr + 1)
        patches = sm[r[:, None, None] + off[:, None], c[:, None, None] + off]
        flat_p = patches.reshape(idx.size, -1)
        k = int(round(0.30 * (flat_p.shape[1] - 1)))
        prominent = vals[idx] - np.partition(flat_p, k, axis=1)[:, k] >= min_prom

        idx, r, c = idx[prominent], r[prominent], c[prominent]
        m = bgr - refine_radius
        core = patches[prominent][:, m : m + 2 * refine_radius + 1, m : m + 2 * refine_radius + 1]
        flat_c = core.reshape(idx.size, -1)
        k = int(round(0.20 * (flat_c.shape[1] - 1)))
        floor = np.partition(flat_c, k, axis=1)[:, k]
        weights = np.clip(core - floor[:, None, None], 0, None).astype(np.float64)
        total = weights.sum(axis=(1, 2))
        shift = np.arange(-refine_radius, refine_radius + 1, dtype=np.float64)
        safe = np.where(total > 0, total, 1.0)
        out[idx, 0] = r + np.where(total > 0, (weights.sum(axis=2) @ shift) / safe, 0.0)
        out[idx, 1] = c + np.where(total > 0, (weights.sum(axis=1) @ shift) / safe, 0.0)
        good[idx] = True

    # 4b) the rare spots near the edge: same test on truncated patches, one by one
    for j in np.flatnonzero(~inner).tolist():
        pr, pc = int(rows[j]), int(cols[j])
        r0, r1 = max(0, pr - bgr), min(h, pr + bgr + 1)
        c0, c1 = max(0, pc - bgr), min(w, pc + bgr + 1)
        if float(vals[j]) - _percentile(sm[r0:r1, c0:c1], 30.0) < min_prom:
            continue
        out[j, :2] = _centroid(sm, pr, pc, refine_radius)
        good[j] = True

    peaks = out[good]
    if not len(peaks):
        return empty, sm
    return peaks[np.argsort(peaks[:, 2])[::-1]], sm


def detect(
    image,
    blur_sigma=1.2,
    min_distance=6,
    peak_threshold=4.0,
    refine_radius=3,
    snr=None,
):
    """Detect bright local-max peaks. Returns (N,3) [row, col, value] and the smoothed image.

    Peaks are local maxima of the Gaussian-smoothed image above peak_threshold
    that stand out from their surroundings; positions are refined to sub-pixel
    precision by an intensity-weighted centroid.

    If snr is given, the threshold is raised to snr * (robust noise of the
    smoothed image) whenever that exceeds peak_threshold, so noisy frames do
    not produce false spots.

    The image should have its background subtracted (subtract_background).
    The defaults differ from those of process(); analyze_frame() gives the
    spots that process() finds.
    """
    img = np.nan_to_num(np.asarray(image, dtype=np.float32))
    return _find_peaks(img, blur_sigma, min_distance, peak_threshold, refine_radius, snr)


def center(peaks, center_rc, alpha=0.20, max_dist=None):
    """Pick the peak closest to center_rc (brightness-weighted). Lower score wins."""
    if peaks is None or peaks.size == 0:
        return None, None

    target = np.asarray(center_rc, dtype=np.float32)
    coords, vals = peaks[:, :2], peaks[:, 2]
    d2 = ((coords - target) ** 2).sum(axis=1)
    idx = np.arange(len(peaks))

    if max_dist is not None:
        keep = d2 <= max_dist**2
        if not keep.any():
            return None, None
        coords, vals, d2, idx = coords[keep], vals[keep], d2[keep], idx[keep]

    dscore = d2 / max(float(d2.max()), 1e-12)
    iscore = vals / max(float(vals.max()), 1e-12)
    best = int(np.argmin(dscore - alpha * iscore))
    return coords[best].copy(), int(idx[best])


# --------------------------------------------------------------------------
# lattice
# --------------------------------------------------------------------------

_NAN_FIT = (np.full(2, np.nan), np.full((2, 2), np.nan), 0, np.nan)


def fit_lattice(peaks, origin, G, tol=3.0, min_peaks=4, n_iter=3, rot_tol=0.12):
    """Least-squares fit of  p = origin + h*g1 + k*g2  to the detected peaks.

    Each peak gets the integer (h, k) of the nearest node of the starting
    lattice (origin, G); peaks further than tol pixels from any node are
    ignored. Whatever reflections happen to be excited in this frame are
    used, so no particular spot has to be present.

    The first pass also accepts spots displaced by up to rot_tol radians
    (about 7 degrees) of rotation about the origin, so a grain rotated or
    strained against the starting lattice is still indexed; later passes
    start from the refined lattice and use the strict tol.

    Returns (origin, G, n_used, resid) where resid is the RMS misfit in
    pixels, or NaNs with n_used = 0 when fewer than min_peaks spots index.
    """
    if peaks is None or len(peaks) < min_peaks:
        return _NAN_FIT

    pts = np.asarray(peaks[:, :2], dtype=np.float64)
    weights = np.sqrt(np.clip(np.asarray(peaks[:, 2], dtype=np.float64), 1e-6, None))
    o = np.asarray(origin, dtype=np.float64)
    G = np.asarray(G, dtype=np.float64)

    half_cell = 0.45 * np.linalg.norm(G, axis=1).min()
    last_key = None
    for it in range(n_iter):
        rel = pts - o
        hk = rel @ np.linalg.inv(G)
        hki = np.rint(hk)
        miss = (hk - hki) @ G
        limit = tol
        if it == 0:
            limit = np.minimum(tol + rot_tol * np.sqrt((rel * rel).sum(axis=1)), half_cell)
        ok = np.flatnonzero(np.sqrt((miss * miss).sum(axis=1)) < limit)
        # peaks are sorted brightest first -> keep the brightest per node
        key, first = np.unique(hki[ok, 0] * 4096 + hki[ok, 1], return_index=True)
        sel = ok[first]
        if sel.size < min_peaks:
            return _NAN_FIT
        key = (sel, key)
        if last_key is not None and np.array_equal(key[0], last_key[0]) and np.array_equal(key[1], last_key[1]):
            break  # same spots, same indices: the fit would not change any more
        last_key = key

        H = hki[sel]
        dev = H - H.mean(axis=0)
        sxx, syy, sxy = dev[:, 0] @ dev[:, 0], dev[:, 1] @ dev[:, 1], dev[:, 0] @ dev[:, 1]
        if sxx * syy - sxy * sxy < 1e-9:
            return _NAN_FIT  # all spots on one line: lattice not determined
        A = np.empty((sel.size, 3))
        A[:, 0] = 1.0
        A[:, 1:] = H
        Aw = A * weights[sel, None]
        X = np.linalg.solve(Aw.T @ Aw, Aw.T @ (pts[sel] * weights[sel, None]))
        o, G = X[0], X[1:]
        if abs(G[0, 0] * G[1, 1] - G[0, 1] * G[1, 0]) < 1e-6:
            return _NAN_FIT

    res = pts[sel] - A @ X
    dof = max(1, 2 * sel.size - 6)
    return o, G, int(sel.size), float(np.sqrt((res * res).sum() / dof))


def reference_lattice(mean_frame, center_rc=None, r_min=5.0, rel_threshold=0.03, g1_towards=(1.0, -1.0),
                      **detect_kw):
    """Origin and basis vectors (g1, g2) from a mean diffraction pattern.

    The direct beam is the bright peak nearest center_rc (default: detector
    centre). The two basis vectors are the shortest vector from it to another
    spot and the shortest one not collinear with it. Both are then refined by
    a lattice fit through every spot of the mean pattern. Spots closer than
    r_min pixels to the direct beam are taken for a part of it.

    The same lattice has four equally good pairs, (g1, g2), (g2, -g1),
    (-g1, -g2) and (-g2, g1). The one returned has g1 pointing most nearly
    along g1_towards (row, col; default down and to the left in the displayed
    pattern) and g2 counter-clockwise from g1. So two scans of the same
    sample get the same axes and the same reflection indices (h, k), instead
    of whichever spot happened to come out a hair closer to the direct beam.

    Returns (origin, G, peaks).
    """
    img = subtract_background(mean_frame)
    if center_rc is None:
        center_rc = (img.shape[0] / 2, img.shape[1] / 2)
    detect_kw.setdefault("blur_sigma", 1.0)
    detect_kw.setdefault("min_distance", 4)
    detect_kw.setdefault("peak_threshold", rel_threshold * float(img.max()))
    peaks, _ = detect(img, **detect_kw)

    origin, c_idx = center(peaks, center_rc)
    if origin is None:
        raise ValueError("No peaks found in the reference pattern.")

    vecs = np.delete(peaks[:, :2], c_idx, axis=0).astype(np.float64) - origin
    radii = np.linalg.norm(vecs, axis=1)
    vecs, radii = vecs[radii >= r_min], radii[radii >= r_min]
    if len(vecs) < 2:
        raise ValueError("Need at least two diffracted spots in the mean pattern to define a lattice; check the data, "
                         "or give the starting origin and G yourself.")

    g1 = vecs[np.argmin(radii)]
    sin = np.abs(g1[0] * vecs[:, 1] - g1[1] * vecs[:, 0]) / (np.linalg.norm(g1) * radii)
    cand = np.flatnonzero(sin > 0.5)
    if cand.size == 0:
        raise ValueError("All spots are collinear; cannot pick g2.")
    g2 = vecs[cand[np.argmin(radii[cand])]]

    if g1[0] * g2[1] - g1[1] * g2[0] < 0:
        g2 = -g2  # right-handed pair: g2 is counter-clockwise from g1 in the displayed pattern
    # of the four equivalent right-handed pairs take the one whose g1 points along g1_towards
    towards = np.asarray(g1_towards, dtype=np.float64)
    pairs = [(g1, g2), (g2, -g1), (-g1, -g2), (-g2, g1)]
    g1, g2 = max(pairs, key=lambda pair: float(pair[0] @ towards) / np.linalg.norm(pair[0]))
    G0 = np.stack([g1, g2])
    o, G, n, _ = fit_lattice(peaks, origin, G0, min_peaks=3)
    if n == 0:
        o, G = np.asarray(origin, dtype=np.float64), G0
    return o, G, peaks


# parameters of process() / analyze_frame() and their default values
PROCESS_DEFAULTS = {
    "blur_sigma": 1.0,
    "min_distance": 4,
    "peak_threshold": 5.0,
    "refine_radius": 3,
    "snr": 6.0,
    "tol": 3.0,
    "min_peaks": 4,
}


def _check_params(kw):
    # a misspelt parameter must not be ignored: the run would silently use the default
    unknown = sorted(set(kw) - set(PROCESS_DEFAULTS))
    if unknown:
        raise TypeError(f"unknown parameter(s) {', '.join(unknown)}; known: {', '.join(PROCESS_DEFAULTS)}")
    if kw.get("min_distance", 1) < 1:
        raise ValueError("min_distance must be at least 1.")


def _analyze(img, origin, G, **kw):
    # img is already background-subtracted
    kw = {**PROCESS_DEFAULTS, **kw}
    peaks, _ = _find_peaks(
        img, kw["blur_sigma"], kw["min_distance"], kw["peak_threshold"], kw["refine_radius"], kw["snr"]
    )
    return peaks, fit_lattice(peaks, origin, G, tol=kw["tol"], min_peaks=kw["min_peaks"])


def analyze_frame(frame, origin, G, tol=3.0, min_peaks=4, **detect_kw):
    """Background-subtract one diffraction pattern, detect its spots and fit the lattice.

    Returns (peaks, fit) with fit = (origin, G, n_used, resid).
    """
    _check_params(detect_kw)
    return _analyze(subtract_background(frame), origin, G, tol=tol, min_peaks=min_peaks, **detect_kw)


# --------------------------------------------------------------------------
# whole-scan processing (block by block, never the whole file in memory)
# --------------------------------------------------------------------------


def _process_block(args):
    # frame-by-frame reference implementation (backend="reference"); the
    # production path is detect_batch.process_block, which returns the same numbers
    filename, dtype, offset, shape, idx, origin, G, bf_radius, kw = args
    cv2.setNumThreads(1)
    # plain-ndarray view of the mapping (still nothing loaded): cheaper per-frame indexing
    data = np.asarray(np.memmap(filename, dtype=dtype, mode="r", offset=offset, shape=shape))

    n = len(idx)
    out_o = np.full((n, 2), np.nan, dtype=np.float32)
    out_G = np.full((n, 2, 2), np.nan, dtype=np.float32)
    out_n = np.zeros(n, dtype=np.int16)
    out_res = np.full(n, np.nan, dtype=np.float32)
    out_i0 = np.zeros(n, dtype=np.float32)

    spots = [np.empty((0, 3), dtype=np.float32)]
    counts = np.zeros(n, dtype=np.int32)

    r0, c0 = (int(round(float(v))) for v in origin)
    for j, i in enumerate(idx):
        frame = subtract_background(data[i])
        peaks, (o, g, used, res) = _analyze(frame, origin, G, **kw)
        spots.append(peaks)
        counts[j] = len(peaks)
        out_o[j], out_G[j], out_n[j], out_res[j] = o, g, used, res
        out_i0[j] = frame[
            max(0, r0 - bf_radius) : r0 + bf_radius + 1,
            max(0, c0 - bf_radius) : c0 + bf_radius + 1,
        ].sum()

    del data
    return out_o, out_G, out_n, out_res, out_i0, np.concatenate(spots), counts


def usable_cores():
    """Logical CPUs this process may use (respects taskset / container CPU sets)."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:  # not available outside Linux
        return os.cpu_count() or 1


def resolve_jobs(n_jobs=None):
    """Number of workers: None or 0 = all usable cores; n > 0 = n, but at most
    the usable cores (the work is pure computation, more workers than cores
    only add start-up time); n < 0 counts back from all cores (-1 = all,
    -2 = all but one, ...)."""
    cores = usable_cores()
    if not n_jobs:
        return cores
    if n_jobs < 0:
        return max(1, cores + 1 + int(n_jobs))
    return min(int(n_jobs), cores)


# With n_jobs=None, fewer frames than this are done in-process: starting the
# worker processes (0.3-0.4 s) then costs as much as the extra cores give back.
_MIN_PARALLEL = 2048

BACKENDS = ("cpu", "gpu", "auto", "reference")


def _gpu_module():
    """cupy if it is installed and a CUDA device answers, otherwise None."""
    try:
        import cupy

        return cupy if cupy.cuda.is_available() else None
    except Exception:
        return None


def _gpu_pays_off(task, n_jobs, xp):
    """backend="auto": time one block on the GPU and on the CPU.

    Returns (use_gpu, explanation). The GPU is used only if it returns the
    same lattices as the CPU code and is faster than the CPU would be with
    n_jobs workers scaling ideally (so it has to win clearly).
    """
    from .detect_batch import process_block

    n = len(task[4])
    try:
        process_block(task, xp=xp, dense="xp")  # first call compiles the GPU kernels
        t = time.perf_counter()
        gpu = process_block(task, xp=xp, dense="xp")
        t_gpu = time.perf_counter() - t
    except Exception as exc:
        return False, f"GPU run failed ({type(exc).__name__}: {exc})"
    process_block(task)
    t = time.perf_counter()
    cpu = process_block(task)
    t_cpu = (time.perf_counter() - t) / n_jobs

    rates = f"GPU {n / t_gpu:.0f} frames/s, CPU up to {n / t_cpu:.0f} frames/s with {n_jobs} worker(s)"
    same = np.array_equal(gpu[2], cpu[2]) and np.allclose(gpu[1], cpu[1], rtol=0, atol=1e-4, equal_nan=True)
    if not same:
        return False, "GPU results differ from the CPU results; " + rates
    return t_gpu < t_cpu, rates


def is_mapped(data):
    """True if the values of data are those of a file (a copy of a memmap still has that type, but no file)."""
    return isinstance(data, np.memmap) and data.filename is not None and data.mode != "c"


def _fingerprint(data):
    # tells whether a saved result belongs to these data: time of the last change of the file and 64 of its
    # frames (reading all of a large scan would take as long as processing it)
    digest = hashlib.sha256(repr((data.shape, data.dtype.str, os.stat(data.filename).st_mtime_ns)).encode())
    for i in np.unique(np.linspace(0, len(data) - 1, 64).astype(int)) if len(data) else ():
        digest.update(np.asarray(data[i]).tobytes())
    return digest.hexdigest()


def _mapped_file(data):
    """(filename, dtype, offset, shape) with which a worker can map `data` again.

    memmap.offset is that of the original mapping even for a slice such as
    data[100:200], so the true position in the file is worked out from the
    memory address.
    """
    if not is_mapped(data):
        raise TypeError("process() needs an array mapped from a file, not a copy or a changed one: load4dmrc(...).data "
                        "or np.load(..., mmap_mode='r'). analyze() takes any array.")
    if data.ndim != 3:
        raise ValueError(f"process() needs data of shape (frames, rows, cols), not {data.shape}.")
    if not data.flags.c_contiguous:
        raise ValueError("process() needs a contiguous part of the file; choose frames with indices= instead.")
    mapping_start = int(data.offset) - int(data.offset) % mmap.ALLOCATIONGRANULARITY
    mapping = np.frombuffer(data._mmap, dtype=np.uint8)
    offset = mapping_start + data.ctypes.data - mapping.ctypes.data
    return data.filename, data.dtype.str, offset, data.shape


def _frame_indices(indices, n_frames):
    # frame numbers as int64; a boolean mask over the scan is accepted too
    if indices is None:
        return np.arange(n_frames)
    indices = np.asarray(indices)
    if indices.dtype == bool:
        if indices.size != n_frames:
            raise ValueError(f"The mask in indices has {indices.size} points, the scan {n_frames} frames.")
        return np.flatnonzero(indices)
    if indices.size and not np.issubdtype(indices.dtype, np.integer):
        raise TypeError(f"indices must be whole frame numbers or a boolean mask, not {indices.dtype}.")
    indices = indices.astype(np.int64)
    if indices.size and not (indices.min() >= 0 and indices.max() < n_frames):
        raise IndexError(f"indices must lie between 0 and {n_frames - 1}.")
    return indices


def process(
    data,
    origin,
    G,
    indices=None,
    chunk=1024,
    n_jobs=None,
    bf_radius=4,
    progress=True,
    backend="cpu",
    keep_peaks=True,
    **kw,
):
    """Fit the lattice in every diffraction pattern of a memory-mapped scan.

    data     : np.memmap of shape (n_frames, rows, cols), e.g. load4dmrc(...).data.
               Only its file name / offset are passed to the workers; each
               worker maps the file itself and reads a few frames at a time.
    indices  : frame indices to process, or a boolean mask over the scan
               (default: all). Use a sparse subset for quick trial runs.
    chunk    : largest number of frames per work unit; smaller units are used
               when needed to give every worker several of them.
    n_jobs   : number of worker processes. None = every core this process may
               use (jobs under ~2000 frames stay in this process), 1 = run in
               this process, negative = count back from all cores (-1 = all,
               -2 = all but one). Never more workers than cores or work units.
    backend  : "cpu"       block-wise numpy/OpenCV code in n_jobs processes (default);
               "gpu"       spot detection on a CUDA GPU through cupy, driven from
                           this process (n_jobs is ignored); needs cupy;
               "auto"      times one block on the GPU and on the CPU and takes
                           the GPU only if it is faster and returns the same
                           lattices; plain "cpu" when there is no usable GPU;
               "reference" the frame-by-frame code the others are checked
                           against (about 3x slower).
               "cpu" and "reference" return the same numbers bit for bit. The
               GPU code does so on processors with fused multiply-add; without
               it spot positions may differ in the last digits.
    keep_peaks : also return every detected spot (about 9 MB per saved scan);
               needed for per-reflection maps (analysis.reflection_maps).
    kw       : tol, min_peaks and the detect parameters (blur_sigma,
               min_distance, peak_threshold, refine_radius, snr); the
               defaults are in PROCESS_DEFAULTS.

    Returns a dict with per-frame arrays: origin (n,2), G (n,2,2), n_peaks,
    resid, i0 (direct-beam intensity = virtual bright field), plus indices
    and n_frames so the result can be put back on the scan grid, and its
    provenance: source (file name), start_origin, start_G, params (the kw
    as JSON text), bf_radius, fingerprint (of the data), backend and created
    (local time).
    With keep_peaks also peaks (K, 3) float32 [row, col, height], the spots
    of all frames one after another (brightest first inside a frame), and
    peak_counts (n,), the number of spots of each frame.
    """
    from .detect_batch import process_block  # imported here: detect_batch imports this module

    common = _mapped_file(data)
    fingerprint = _fingerprint(data)  # before the run, so that a change of the file during it is noticed later
    filename, dtype, offset, shape = common
    if _fingerprint(np.memmap(filename, dtype=dtype, mode="r", offset=offset, shape=shape)) != fingerprint:
        raise ValueError(f"{filename} has been replaced since it was opened; open it again.")
    _check_params(kw)
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}, not {backend!r}.")
    n_frames = data.shape[0]
    indices = _frame_indices(indices, n_frames)
    origin = np.asarray(origin, dtype=np.float64)
    G = np.asarray(G, dtype=np.float64)

    def task(block):
        return common + (block, origin, G, bf_radius, kw)

    automatic = not n_jobs
    n_jobs = resolve_jobs(n_jobs)
    if automatic and len(indices) < _MIN_PARALLEL:
        n_jobs = 1

    if backend in ("gpu", "auto"):
        xp = _gpu_module()
        if backend == "gpu" and xp is None:
            raise RuntimeError("backend='gpu' needs cupy and a CUDA device; use 'cpu' or 'auto'.")
        if backend == "auto":
            if xp is None:
                use_gpu, why = False, "no usable GPU (cupy with a CUDA device)"
            else:
                use_gpu, why = _gpu_pays_off(task(indices[:256]), n_jobs, xp)
            backend = "gpu" if use_gpu else "cpu"
            if progress:
                print(f"backend auto -> {backend}: {why}")

    if backend == "gpu":
        worker, n_jobs = partial(process_block, xp=xp, dense="xp"), 1
    elif backend == "reference":
        worker = _process_block
    else:
        worker = process_block

    if n_jobs > 1:
        # at least ~4 work units per worker, so that no worker idles at the end
        chunk = max(64, min(chunk, -(-len(indices) // (4 * n_jobs))))
    tasks = [task(indices[i : i + chunk]) for i in range(0, len(indices), chunk)]
    n_jobs = max(1, min(n_jobs, len(tasks)))
    parts = []

    def collect(results):
        for k, part in enumerate(results, 1):
            parts.append(part)
            if progress:
                print(f"\rblock {k}/{len(tasks)}", end="", flush=True)
        if progress:
            print()

    if n_jobs == 1:
        threads = cv2.getNumThreads()  # the worker sets it to 1; leave the caller's OpenCV as it was
        try:
            collect(map(worker, tasks))
        finally:
            cv2.setNumThreads(threads)
    else:
        # spawn (not fork): OpenCV's thread pool does not survive forking
        try:
            with ProcessPoolExecutor(n_jobs, mp_context=get_context("spawn")) as pool:
                collect(pool.map(worker, tasks))
        except BrokenProcessPool as exc:
            raise RuntimeError(
                "The worker processes could not run. In a script, put the call under `if __name__ == \"__main__\":`, "
                "or use n_jobs=1. A worker is also stopped by the system when the memory runs out.") from exc

    if parts:
        o, g, n, res, i0, peaks, counts = (np.concatenate(x) for x in zip(*parts, strict=True))
    else:
        o, g, n, res, i0, peaks, counts = (np.zeros(s, t) for s, t in (
            ((0, 2), np.float32), ((0, 2, 2), np.float32), (0, np.int16), (0, np.float32),
            (0, np.float32), ((0, 3), np.float32), (0, np.int32)))
    spots = {"peaks": peaks, "peak_counts": counts} if keep_peaks else {}
    return {
        **spots,
        "indices": indices,
        "n_frames": n_frames,
        "origin": o,
        "G": g,
        "n_peaks": n,
        "resid": res,
        "i0": i0,
        # provenance, so that a saved result can be interpreted later
        "backend": backend,
        "source": os.path.basename(str(data.filename)),
        "start_origin": origin,
        "start_G": G,
        "params": json.dumps(kw, sort_keys=True, default=float),
        "bf_radius": bf_radius,
        "fingerprint": fingerprint,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def _npz_path(path):
    # numpy appends .npz to a name without it when saving, but not when loading
    path = os.fspath(path)
    return path if path.endswith(".npz") else path + ".npz"


def save_result(path, result):
    """Save the dict from process() as a compressed .npz file; missing folders are created.

    An existing file is replaced only once the new one is complete.
    """
    path = _npz_path(path)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    part = f"{path}.{os.getpid()}.part"
    try:
        with open(part, "wb") as f:
            np.savez_compressed(f, **result)
        os.replace(part, path)
    finally:
        if os.path.exists(part):
            os.remove(part)


def load_result(path):
    """Load what save_result() wrote. It is not checked against any scan, see load_matching_result()."""
    with np.load(_npz_path(path)) as f:
        out = {k: f[k] for k in f.files}
    for key in ("n_frames", "bf_radius"):
        if key in out:
            out[key] = int(out[key])
    for key in ("backend", "source", "params", "created", "fingerprint"):
        if key in out:
            out[key] = str(out[key])
    return out


def load_matching_result(path, data, origin, G, *, bf_radius=4, verbose=True, **params):
    """The result saved at path if process(data, origin, G, **params) would give the same, else None.

    Call it with bf_radius and the detection parameters meant for process();
    when it returns None, the reason is printed (unless verbose is False)
    and the scan has to be processed (again). Compared are the name of the
    source file, the time of its last change and 64 of its frames, that all
    frames of data were processed, the starting lattice (to 0.001 px) and
    the detection parameters, where one that was not given counts as its
    default value. A copied or touched file therefore counts as changed.

    A result saved with keep_peaks=False is accepted: check for "peaks" in
    it before using the stored spots.
    """
    _check_params(params)
    path = _npz_path(path)

    def refuse(reason):
        if verbose:
            print(f"saved result not used ({path}): {reason}")

    if not os.path.exists(path):
        return refuse("no such file")
    try:
        saved = load_result(path)
        source, start_origin, start_G = saved["source"], saved["start_origin"], saved["start_G"]
        saved_params = json.loads(saved["params"])
        n_frames, indices = saved["n_frames"], saved["indices"]
        fingerprint, saved_radius = saved["fingerprint"], saved["bf_radius"]
    except KeyError as exc:
        return refuse(f"it does not record how it was made ({exc} is missing)")
    except Exception as exc:  # a damaged file can raise almost anything
        return refuse(f"cannot be read ({type(exc).__name__}: {exc})")

    wanted_source = os.path.basename(str(data.filename))
    if source != wanted_source:
        return refuse(f"computed from {source!r}, not {wanted_source!r}")
    if n_frames != len(data) or not np.array_equal(indices, np.arange(n_frames)):
        return refuse(f"holds {len(indices)} of {n_frames} frames, the scan has {len(data)}")
    if fingerprint != _fingerprint(data):
        return refuse("the data have changed since, or it is another part of the file")
    for name, old, new in (("origin", start_origin, origin), ("G", start_G, G)):
        old, new = np.asarray(old, dtype=np.float64), np.asarray(new, dtype=np.float64)
        if old.shape != new.shape or not np.allclose(old, new, rtol=0, atol=1e-3):
            return refuse(f"different starting lattice ({name} {old.round(3).tolist()}, now {new.round(3).tolist()})")
    old = {**PROCESS_DEFAULTS, **saved_params, "bf_radius": saved_radius}
    new = {**PROCESS_DEFAULTS, **params, "bf_radius": bf_radius}
    changed = [f"{k} {old.get(k)}, now {new.get(k)}" for k in sorted({*old, *new}) if old.get(k) != new.get(k)]
    if changed:
        return refuse("different parameters (" + "; ".join(changed) + ")")
    return saved


# --------------------------------------------------------------------------
# distances, d-spacings and strain
# --------------------------------------------------------------------------


def _polar(F):
    # F = R U for a stack of 2x2 matrices: rotation R, symmetric stretch U
    W, sv, Vt = np.linalg.svd(F)
    return W @ Vt, np.transpose(Vt, (0, 2, 1)) @ (sv[:, :, None] * Vt)


def _crystal_axes(G_ref):
    # rows: e1 along g1, e2 = e1 turned by 90 degrees (row axis towards column axis)
    e1 = G_ref[0] / np.linalg.norm(G_ref[0])
    return np.stack([e1, [-e1[1], e1[0]]])


def _median_lattice(G, n_iter=3):
    """Typical lattice of a set of fitted lattices: median orientation and median stretch.

    The median of each component of G would not do: with grains of different
    orientation the two components of a vector then come from different
    grains and the "median vector" is longer than any measured one.
    """
    G_ref = np.median(G, axis=0)
    for _ in range(n_iter):
        R, U = _polar(np.linalg.inv(G) @ G_ref)
        t = np.median(np.arctan2(R[:, 1, 0], R[:, 0, 0]))
        Q = _crystal_axes(G_ref)
        Um = np.median(Q @ U @ Q.T, axis=0)
        Um = Q.T @ (0.5 * (Um + Um.T)) @ Q
        Rm = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        G_ref = G_ref @ np.linalg.inv(Rm @ Um)
    return G_ref


def measure(
    result,
    scan_shape,
    dq_nm=None,
    ref_mask=None,
    min_peaks=4,
    max_resid=0.6,
):
    """Turn fitted lattices into maps over the scan.

    dq_nm     : reciprocal pixel size (nm^-1 per pixel) for calibrated values.
    ref_mask  : boolean scan-shaped mask of the reference region;
                default is the whole scan. The reference lattice has the
                median orientation and the median stretch of that region.
    min_peaks, max_resid : quality cut; frames failing it are NaN in the maps of
                distances, strain and rotation, but not in n_peaks, resid and bf.

    Returns a dict of scan-shaped maps:
      g1_px, g2_px        spot distances from the direct beam, pixels
      angle_deg           angle between g1 and g2
      d1_A, d2_A          interplanar spacings in angstrom (if dq_nm given)
      dd1_pct, dd2_pct    relative change of d1, d2 against the reference, %
      e11_pct, e22_pct, e12_pct
                          strain tensor in the crystal frame of the reference:
                          axis 1 along g1, axis 2 perpendicular to it (on the
                          side of g2 for a lattice from reference_lattice).
                          The deformation is split into a rotation and a
                          stretch (polar decomposition, F = R U) and the
                          strain is U - 1, so it contains no contribution of
                          the lattice rotation however large that is.
      rot_deg             lattice rotation (the angle of R), positive =
                          counter-clockwise in the diffraction pattern as
                          displayed (row axis down, column axis right); the
                          sign does not depend on which vector is g1 or g2
      n_peaks, resid, bf  quality maps and virtual bright field
      valid               boolean mask of frames that passed the quality cut
    and "G_ref", the reference lattice.

    The strain axes belong to the crystal and the detector, not to the scan:
    axis 1 points along G_ref[0], at np.degrees(np.arctan2(-G_ref[0, 0],
    G_ref[0, 1])) counter-clockwise from the column axis of the displayed
    pattern. How the pattern is turned against the scan has to be calibrated
    separately before a direction can be drawn into a map.
    min_peaks below the value used in process() has no effect.
    """
    n_total = int(result["n_frames"])
    idx = np.asarray(result["indices"])
    if int(np.prod(scan_shape)) != n_total:
        raise ValueError(f"scan_shape {scan_shape} does not match {n_total} frames.")

    if ref_mask is not None and np.shape(ref_mask) not in (tuple(scan_shape), (n_total,)):
        raise ValueError(f"ref_mask has shape {np.shape(ref_mask)}, the scan {tuple(scan_shape)}.")

    def on_grid(values, fill=np.nan, dtype=np.float64):
        full = np.full(n_total, fill, dtype=dtype)
        full[idx] = values
        return full.reshape(scan_shape)

    G = np.asarray(result["G"], dtype=np.float64)
    n_peaks = np.asarray(result["n_peaks"])
    resid = np.asarray(result["resid"], dtype=np.float64)
    ok = np.isfinite(G).all(axis=(1, 2)) & (n_peaks >= min_peaks) & (resid <= max_resid)

    in_ref = ok.copy()
    if ref_mask is not None:
        in_ref &= np.asarray(ref_mask, dtype=bool).reshape(-1)[idx]
    if not in_ref.any():
        raise ValueError("No valid frames in the reference region.")
    G_ref = _median_lattice(G[in_ref])

    g_len = np.full((len(G), 2), np.nan)
    g_len[ok] = np.linalg.norm(G[ok], axis=2)
    ref_len = np.linalg.norm(G_ref, axis=1)

    angle = np.full(len(G), np.nan)
    cosang = (G[ok, 0] * G[ok, 1]).sum(axis=1) / (g_len[ok, 0] * g_len[ok, 1])
    angle[ok] = np.degrees(np.arccos(np.clip(cosang, -1, 1)))

    # reciprocal vectors follow g = F^-T g_ref, i.e. rows G = G_ref F^-1, so the
    # real-space deformation gradient (detector axes) is F = G^-1 G_ref = R U
    R, U = _polar(np.linalg.inv(G[ok]) @ G_ref)
    Q = _crystal_axes(G_ref)
    Uc = np.full((len(G), 2, 2), np.nan)
    Uc[ok] = Q @ U @ Q.T
    rot = np.full(len(G), np.nan)
    rot[ok] = np.degrees(np.arctan2(R[:, 1, 0], R[:, 0, 0]))

    maps = {
        "g1_px": on_grid(g_len[:, 0]),
        "g2_px": on_grid(g_len[:, 1]),
        "angle_deg": on_grid(angle),
        "dd1_pct": on_grid(100 * (ref_len[0] / g_len[:, 0] - 1)),
        "dd2_pct": on_grid(100 * (ref_len[1] / g_len[:, 1] - 1)),
        "e11_pct": on_grid(100 * (Uc[:, 0, 0] - 1)),
        "e22_pct": on_grid(100 * (Uc[:, 1, 1] - 1)),
        "e12_pct": on_grid(100 * Uc[:, 0, 1]),
        "rot_deg": on_grid(rot),
        "n_peaks": on_grid(n_peaks),
        "resid": on_grid(resid),
        "bf": on_grid(result["i0"]),
        "valid": on_grid(ok, fill=False, dtype=bool),
        "G_ref": G_ref,
    }
    if dq_nm is not None:
        maps["d1_A"] = 10.0 / (maps["g1_px"] * dq_nm)
        maps["d2_A"] = 10.0 / (maps["g2_px"] * dq_nm)
    return maps


def median_smooth(image, size=3):
    """NaN-aware median filter; trades spatial resolution for precision.

    Invalid (NaN) points are ignored in the neighbourhoods and stay NaN.
    size must be odd.
    """
    if size % 2 == 0:
        raise ValueError(f"size must be odd, not {size}.")
    image = np.asarray(image, dtype=np.float64)
    pad = size // 2
    padded = np.pad(image, pad, constant_values=np.nan)
    windows = np.lib.stride_tricks.sliding_window_view(padded, (size, size))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)  # all-NaN windows
        out = np.nanmedian(windows, axis=(2, 3))
    out[np.isnan(image)] = np.nan
    return out


# --------------------------------------------------------------------------
# visualisation
# --------------------------------------------------------------------------


def plot_maps(
    maps,
    titles=None,
    units=None,
    diverging=True,
    percentile=99,
    scan_step_nm=None,
    cmap=None,
    ncols=3,
    show=True,
    note=None,
):
    """Plot scan maps side by side, each with its own colour bar.

    maps : a list of 2D arrays, or a single one.

    diverging : True  -> symmetric colour scale around 0 (changes, strain);
                False -> plain scale between the (100-p, p) percentiles.
                A list sets it per map.
    scan_step_nm : scan step; axes are labelled in nm when given.
    note : one line written above the maps (see mark_figure), e.g. the note of
           analysis.distortion_switch to mark maps computed with the distortion
           correction; None = nothing.
    show : call plt.show(); False leaves the figure to the caller.

    Returns (fig, axes).
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    if isinstance(maps, np.ndarray) and maps.ndim == 2:
        maps = [maps]
    n = len(maps)

    def as_list(v):
        return list(v) if isinstance(v, (list, tuple)) else [v] * n

    titles = as_list(titles) if titles is not None else [f"map {k + 1}" for k in range(n)]
    units, diverging, cmap = as_list(units), as_list(diverging), as_list(cmap)

    ncols = min(ncols, n)
    nrows = -(-n // ncols)
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(5.2 * ncols, 4.4 * nrows), constrained_layout=True, squeeze=False
    )

    for k, ax in enumerate(axes.ravel()):
        if k >= n:
            ax.axis("off")
            continue
        img = np.asarray(maps[k], dtype=float)
        rows, cols = img.shape
        finite = img[np.isfinite(img)]
        if finite.size == 0:
            finite = np.zeros(1)

        if diverging[k]:
            vmax = float(np.percentile(np.abs(finite), percentile)) or 1e-12
            kwargs = {"norm": TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)}
            cm = cmap[k] or "coolwarm"
        else:
            lo, hi = np.percentile(finite, [100 - percentile, percentile])
            if hi <= lo:  # nearly constant map, e.g. a mask with few points set
                lo, hi = finite.min(), finite.max()
            kwargs = {"vmin": lo, "vmax": hi if hi > lo else lo + 1e-12}
            cm = cmap[k] or "viridis"

        cm = plt.get_cmap(cm).copy()
        cm.set_bad("0.55")  # frames without a trustworthy fit show as grey
        extent = [0, cols * scan_step_nm, rows * scan_step_nm, 0] if scan_step_nm else None
        im = ax.imshow(img, cmap=cm, origin="upper", extent=extent, interpolation="nearest", **kwargs)
        ax.set_title(titles[k])
        ax.set_xlabel("x, nm" if scan_step_nm else "scan column")
        ax.set_ylabel("y, nm" if scan_step_nm else "scan row")
        clipped = "both" if percentile < 100 else "neither"  # pointed ends = values beyond the scale
        fig.colorbar(im, ax=ax, shrink=0.9, extend=clipped).set_label(units[k] or "")

    mark_figure(fig, note)
    if show:
        plt.show()
    return fig, axes


def mark_figure(fig, note):
    """Write a one-line note in red above a figure; does nothing for note=None.

    Used to mark every figure made with the distortion correction switched on
    (note from analysis.distortion_switch), in plot_maps and in hand-made figures.
    """
    if note:
        fig.suptitle(note, x=0.01, ha="left", fontsize=10, color="tab:red")


def show_frame(frame, peaks=None, fit=None, dq_nm=None, crop=60, ax=None, title=None):
    """One diffraction pattern with detected spots, the fitted lattice and g1/g2.

    fit is the (origin, G, n_used, resid) tuple from fit_lattice/analyze_frame.
    crop is the half-width in pixels of the view around the direct beam
    (None = whole detector).
    """
    import matplotlib.pyplot as plt

    img = subtract_background(frame)
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(np.log1p(np.clip(img, 0, None)), cmap="gray", origin="upper")

    if peaks is not None and len(peaks):
        ax.scatter(
            peaks[:, 1], peaks[:, 0], s=90, facecolors="none", edgecolors="tab:cyan",
            linewidths=1.2, label=f"detected spots ({len(peaks)})",
        )

    h, w = img.shape
    centre = (h / 2, w / 2)
    if fit is not None and fit[2] > 0:
        o, G, used, resid = fit
        centre = o
        order = int(np.ceil(max(h, w) / np.linalg.norm(G, axis=1).min()))
        hk = np.mgrid[-order : order + 1, -order : order + 1].reshape(2, -1).T
        nodes = o + hk @ G
        inside = (nodes[:, 0] >= 0) & (nodes[:, 0] < h) & (nodes[:, 1] >= 0) & (nodes[:, 1] < w)
        ax.scatter(
            nodes[inside, 1], nodes[inside, 0], marker="+", s=50, color="tab:red",
            linewidths=0.9, label=f"fitted lattice ({used} spots, misfit {resid:.2f} px)",
        )
        for g, name, colour in zip(G, ("g1", "g2"), ("gold", "limegreen"), strict=True):
            length = float(np.linalg.norm(g))
            text = f"|{name}| = {length:.2f} px"
            if dq_nm:
                text += f", d = {10 / (length * dq_nm):.3f} Å"
            ax.annotate(
                "", xy=(o[1] + g[1], o[0] + g[0]), xytext=(o[1], o[0]),
                arrowprops={"arrowstyle": "->", "color": colour, "lw": 1.8},
            )
            ax.plot([], [], color=colour, lw=1.8, label=text)
    elif fit is not None:
        ax.plot([], [], " ", label="lattice fit failed (too few spots)")

    if crop:
        ax.set_xlim(centre[1] - crop, centre[1] + crop)
        ax.set_ylim(centre[0] + crop, centre[0] - crop)
    ax.set_xlabel("detector column, px")
    ax.set_ylabel("detector row, px")
    if title:
        ax.set_title(title)
    ax.legend(loc="upper right", fontsize=8, framealpha=0.85)
    return ax
