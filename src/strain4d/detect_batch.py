"""Batched Bragg-spot detection: a whole block of frames at once, on numpy or cupy.

Same algorithm and the same numbers as the per-frame path in detect.py
(subtract_background + _find_peaks + fit_lattice); this is what
detect.process() runs. It is faster than the per-frame code because the row
medians, the noise estimate, the local-maximum test and the spot refinement
are done for many frames in one array operation.

The code is written against an array namespace `xp`:
  xp = numpy : runs on the CPU. dense="cv2" uses OpenCV for the Gaussian blur
               (fastest on a CPU), dense="xp" uses only array operations.
  xp = cupy  : medians, blur, threshold, local maxima, patch gathering,
               prominence and centroids run on the GPU; only a few numbers
               per detected spot come back to the host, where the lattice is
               fitted.

Every place where numpy and cupy differ is in the small helpers at the top
(_to_host, _sorted_last, _kth) -- nothing else is backend specific.
"""

import time

import cv2
import numpy as np

from .detect import PROCESS_DEFAULTS, _percentile
from .fit_batch import fit_lattice_flat

F32 = np.float32
F64 = np.float64


# --------------------------------------------------------------------------
# backend differences (numpy vs cupy) -- all of them live here
# --------------------------------------------------------------------------


def _to_host(a, xp):
    return a if xp is np else xp.asnumpy(a)


_CHOICE = {}  # one-time speed calibration of equivalent numpy code paths


def _faster(key, options, sample):
    """Name of the fastest of several equivalent implementations (measured once per key)."""
    hit = _CHOICE.get(key)
    if hit is None:
        best = {}
        for name, func in options.items():
            for _ in range(3):
                t = time.perf_counter()
                func(sample)
                best[name] = min(best.get(name, np.inf), time.perf_counter() - t)
        hit = _CHOICE[key] = min(best, key=best.get)
    return hit


_INT_SORTS = {
    # radix sort of the 16-bit values
    "stable": lambda a: np.sort(a, axis=-1, kind="stable"),
    # numpy's SIMD sort exists for 32-bit but not 16-bit values on AVX2 machines
    "int32": lambda a: np.sort(a.astype(np.int32), axis=-1),
}
_MEDIANS = {
    "partition": lambda a, ks=None: np.partition(a, ks or ((a.shape[-1] - 1) // 2, a.shape[-1] // 2), axis=-1),
    "sort": lambda a, ks=None: np.sort(a, axis=-1),
}


_ROW_SORTS = {
    # ways to sort the rows of one frame (all give the same medians)
    "int32": lambda a: np.sort(a.astype(np.int32), axis=-1),
    "native": lambda a: np.sort(a, axis=-1),
    "stable": lambda a: np.sort(a, axis=-1, kind="stable"),
}


def _sorted_last(a, xp):
    # values sorted along the last axis (only the values matter, so any algorithm will do)
    if xp is not np:
        return xp.sort(a, axis=-1)
    if a.dtype.kind in "iu" and a.dtype.itemsize <= 2:
        return _INT_SORTS[_faster(("int", a.dtype.str), _INT_SORTS, a[:1])](a)
    return np.sort(a, axis=-1)


def _kth(a, ks, xp):
    # order statistics ks (tuple of ints) along the last axis -> one array per k
    if xp is not np:
        part = xp.sort(a, axis=-1)  # cupy.partition sorts fully anyway
    elif a.shape[-1] >= 1024:
        part = _MEDIANS[_faster(("kth", a.dtype.str, a.shape[-1]), _MEDIANS, a[:1])](a, tuple(sorted(set(ks))))
    else:
        part = np.partition(a, tuple(sorted(set(ks))), axis=-1)
    return [part[..., k] for k in ks]


def _median_last(a, xp):
    # exact median along the last axis, mean of the two middle values in float64
    n = a.shape[-1]
    lo, hi = _kth(a, ((n - 1) // 2, n // 2), xp)
    return 0.5 * (lo.astype(F64) + hi.astype(F64))


# --------------------------------------------------------------------------
# dense stage: background, blur, threshold, local maxima
# --------------------------------------------------------------------------


def _subtract_background(raw, xp):
    """Row medians removed, float32 -- detect.subtract_background for a (m, h, w) block."""
    n = raw.shape[2]
    lo, hi = (n - 1) // 2, n // 2
    if raw.dtype.kind in "iu" and raw.dtype.itemsize <= 2:
        ordered = _sorted_last(raw, xp)
        median = 0.5 * (ordered[:, :, lo].astype(F32) + ordered[:, :, hi].astype(F32))
        return xp.subtract(raw, median[:, :, None], dtype=F32)  # = raw.astype(float32) - median
    img = raw.astype(F32)
    missing = ~xp.isfinite(img)
    if not missing.any():
        ordered = _sorted_last(img, xp)
        return img - (0.5 * (ordered[:, :, lo] + ordered[:, :, hi]))[:, :, None]
    # medians of the pixels that are there: the missing ones are sorted to the end of the row
    ordered = _sorted_last(xp.where(missing, xp.inf, img).astype(F32), xp)
    count = n - missing.sum(axis=2)[:, :, None]
    middle = xp.maximum(count - 1, 0) // 2, xp.minimum(count // 2, n - 1)
    lo, hi = (xp.take_along_axis(ordered, k, axis=2) for k in middle)
    median = xp.where(count > 0, 0.5 * (lo + hi), 0).astype(F32)
    return xp.where(missing, 0, xp.where(missing, 0, img) - median).astype(F32)


def _blur_ksize(blur_sigma):
    return 2 * max(1, int(np.ceil(3 * blur_sigma))) + 1 if blur_sigma > 0 else 0


def _blur_cv2(img, ksize, sigma):
    # also returns max |sm| of each frame, taken while the frame is still in the CPU cache
    sm = np.empty_like(img)
    peak = np.empty(len(img), dtype=F64)
    for j in range(len(img)):
        cv2.GaussianBlur(img[j], (ksize, ksize), sigma, dst=sm[j])
        peak[j] = cv2.norm(sm[j], cv2.NORM_INF)
    return sm, peak


def _blur_xp(img, ksize, sigma, xp):
    """cv2.GaussianBlur(img, (ksize, ksize), sigma) for float32 (m, h, w), bit for bit.

    Same kernel (cv2.getGaussianKernel, float32), same border (REFLECT_101),
    and the same rounding: OpenCV's float32 filter accumulates with fused
    multiply-add, rows first (taps left to right), then columns (centre tap,
    then symmetric pairs). A float32 FMA is reproduced by doing the
    multiply-add in float64 (the product of two float32 is exact there) and
    rounding the result to float32.
    """
    k = [float(v) for v in cv2.getGaussianKernel(ksize, sigma, cv2.CV_32F).ravel()]
    p = ksize // 2
    _, h, w = img.shape

    pad = xp.pad(img, ((0, 0), (0, 0), (p, p)), mode="reflect").astype(F64)
    acc = (pad[:, :, 0:w] * k[0]).astype(F32)
    for j in range(1, ksize):
        acc = (acc.astype(F64) + pad[:, :, j : j + w] * k[j]).astype(F32)

    pad = xp.pad(acc, ((0, 0), (p, p), (0, 0)), mode="reflect")  # float32
    out = (pad[:, p : p + h].astype(F64) * k[p]).astype(F32)
    for j in range(1, p + 1):
        pair = (pad[:, p - j : p - j + h] + pad[:, p + j : p + j + h]).astype(F64)  # float32 sum
        out = (out.astype(F64) + pair * k[p + j]).astype(F32)
    return out


_KERNELS = {}


def _ellipse(min_distance):
    """OpenCV's elliptical structuring element and its rows as (dy, half_width) runs."""
    hit = _KERNELS.get(min_distance)
    if hit is None:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * min_distance + 1,) * 2)
        runs = []
        for dy, row in zip(range(-min_distance, min_distance + 1), kernel, strict=True):
            nz = np.flatnonzero(row)
            if nz.size == 0:
                continue
            half = (nz.size - 1) // 2
            if nz.size % 2 == 0 or nz[0] != min_distance - half or nz[-1] != min_distance + half:
                runs = None  # not a centred run: cannot happen for an ellipse
                break
            runs.append((dy, half))
        hit = _KERNELS[min_distance] = (kernel, runs)
    return hit


def _dilate_xp(sm, min_distance, xp):
    """cv2.dilate(sm, MORPH_ELLIPSE kernel) for a (m, h, w) block; exact (max has no rounding).

    Each row of the ellipse is a centred horizontal run, so the dilation is the
    maximum over the kernel rows of a horizontal running maximum. Pixels
    outside the image do not take part (as with OpenCV's default border).
    """
    kernel, runs = _ellipse(min_distance)
    m, h, w = sm.shape
    if runs is None:  # generic footprint: one pass per kernel pixel
        runs_full = [(dy - min_distance, dx - min_distance) for dy, dx in zip(*np.nonzero(kernel), strict=True)]
        pad = xp.full((m, h + 2 * min_distance, w + 2 * min_distance), -np.inf, dtype=sm.dtype)
        pad[:, min_distance : min_distance + h, min_distance : min_distance + w] = sm
        out = None
        for dy, dx in runs_full:
            part = pad[:, min_distance + dy : min_distance + dy + h, min_distance + dx : min_distance + dx + w]
            out = part.copy() if out is None else xp.maximum(out, part, out=out)
        return out

    dmax = max(abs(dy) for dy, _ in runs)
    pmax = max(half for _, half in runs)
    pad = xp.full((m, h + 2 * dmax, w + 2 * pmax), -np.inf, dtype=sm.dtype)
    pad[:, dmax : dmax + h, pmax : pmax + w] = sm

    needed = {half for _, half in runs}
    running = {0: pad[:, :, pmax : pmax + w]}  # horizontal running max, by half-width
    cur = running[0]
    for half in range(1, pmax + 1):
        cur = xp.maximum(cur, pad[:, :, pmax - half : pmax - half + w])
        cur = xp.maximum(cur, pad[:, :, pmax + half : pmax + half + w], out=cur)
        if half in needed:
            running[half] = cur

    out = None
    for dy, half in runs:
        part = running[half][:, dmax + dy : dmax + dy + h]
        out = part.copy() if out is None else xp.maximum(out, part, out=out)
    return out


def _thresholds(sm, peak_threshold, snr, xp):
    """Per-frame threshold in float64 (host) -- the snr rule of detect._find_peaks."""
    m = sm.shape[0]
    if snr is None:
        return np.full(m, float(peak_threshold))
    sample = sm[:, ::4, ::4].reshape(m, -1)
    centre = _median_last(sample, xp).astype(F32)
    mad = _median_last(xp.abs(sample - centre[:, None]), xp)
    noise = 1.4826 * _to_host(mad, xp)
    return np.maximum(float(peak_threshold), snr * noise)


def _dense(raw, blur_sigma, peak_threshold, snr, xp, use_cv2):
    """Background-subtracted block, smoothed block, max |smoothed| per frame (arrays
    of xp) and the per-frame thresholds (host float64).
    use_cv2: blur by OpenCV frame by frame (numpy only)."""
    raw = xp.asarray(raw)
    img = _subtract_background(raw, xp)

    ksize = _blur_ksize(blur_sigma)
    peak = None
    if not ksize:
        sm = img
    elif use_cv2:
        sm, peak = _blur_cv2(img, ksize, blur_sigma)
    else:
        sm = _blur_xp(img, ksize, blur_sigma, xp)
    if peak is None:
        peak = xp.maximum(sm.max(axis=(1, 2)), -sm.min(axis=(1, 2))).astype(F64)

    thr64 = _thresholds(sm, peak_threshold, snr, xp)
    return img, sm, thr64, peak


def _dense_frames(raw, ksize, blur_sigma, peak_threshold, snr, min_distance, box, sm=None):
    """CPU version of _dense + the threshold test, one frame at a time.

    Same numbers as the block-wise code; it is faster because every step works
    on a frame that is still in the CPU cache (a float32 frame is 256 kB, a
    block of them is not cacheable), and the noise needs one sort instead of two.

    Returns sm (m, h, w), thr64 (m,), peak (m,), the flat indices of the pixels
    at or above the threshold outside the border (ascending), and the
    bright-field boxes (m, bh, bw) of the background-subtracted frames (or None).
    sm: optional (>= m, h, w) float32 buffer to write the smoothed frames into
    (reusing it between blocks avoids mapping fresh memory every time).
    """
    m, h, w = raw.shape
    b = min_distance
    lo, hi = (w - 1) // 2, w // 2
    # buffer the rows are sorted in: int32 where numpy has a SIMD sort for 32-bit
    # but not for 16-bit values (AVX2), the frame's own type otherwise
    kind = _faster(("rows", raw.dtype.str, w), _ROW_SORTS, raw[0])
    order = np.empty((h, w), dtype=np.int32 if kind == "int32" else raw.dtype)
    kind = "stable" if kind == "stable" else None
    order_lo, order_hi = order[:, lo], order[:, hi]
    frame = np.empty((h, w), dtype=F32)
    sm = np.empty((m, h, w), dtype=F32) if sm is None else sm[:m]
    peak = np.empty(m, dtype=F64)
    thr64 = np.full(m, float(peak_threshold))
    boxes = None if box is None else np.empty((m,) + frame[box].shape, dtype=F32)

    sample = np.empty(sm[0, ::4, ::4].shape, dtype=F32)
    flat_sample = sample.reshape(-1)
    n = flat_sample.size
    slo, shi = (n - 1) // 2, n // 2
    dev = np.empty(n, dtype=F32)
    above = np.empty((h - 2 * b, w), dtype=bool)
    flat_above = above.reshape(-1)
    hits = []

    for j in range(m):
        # row medians: exact, from the sorted rows -- detect.subtract_background
        np.copyto(order, raw[j])
        order.sort(axis=-1, kind=kind)
        median = 0.5 * (order_lo.astype(F32) + order_hi.astype(F32))
        np.copyto(frame, raw[j])
        np.subtract(frame, median[:, None], out=frame)
        if boxes is not None:
            boxes[j] = frame[box]

        s = sm[j]
        cv2.GaussianBlur(frame, (ksize, ksize), blur_sigma, dst=s)
        peak[j] = cv2.norm(s, cv2.NORM_INF)

        thr = thr64[j]
        if snr is not None:
            # robust noise = 1.4826 * median(|sample - median(sample)|). The sorted
            # sample minus its median is V-shaped in magnitude, so the k-th smallest
            # deviation is the smallest "larger end" of any window of k+1 neighbours.
            np.copyto(sample, s[::4, ::4])
            flat_sample.sort()
            centre = F32(0.5 * (float(flat_sample[slo]) + float(flat_sample[shi])))
            np.subtract(flat_sample, centre, out=dev)
            np.abs(dev, out=dev)
            d_lo = np.maximum(dev[: n - slo], dev[slo:]).min()
            d_hi = d_lo if shi == slo else np.maximum(dev[: n - shi], dev[shi:]).min()
            thr = thr64[j] = max(thr, snr * (1.4826 * (0.5 * (float(d_lo) + float(d_hi)))))

        np.greater_equal(s[b : h - b], F32(thr), out=above)
        idx = flat_above.nonzero()[0]
        idx += (j * h + b) * w
        hits.append(idx)

    flat = np.concatenate(hits)
    col = flat % w
    flat = flat[(col >= b) & (col < w - b)]
    return sm, thr64, peak, flat, boxes


SPARSE_LIMIT = 0.02  # above this fraction of pixels over threshold, dilate the whole block instead


def _local_maxima(sm, thr64, peak, min_distance, xp, sparse=True):
    """Flat indices (ascending) of the local-maximum pixels of a smoothed (m, h, w) block.

    A pixel is a local maximum when  sm >= dilate(sm) - eps  and  sm >= threshold,
    excluding a border of min_distance pixels -- exactly detect._find_peaks step 2.

    The dilation is only evaluated where it matters, at the few pixels above
    the threshold (gather of their elliptical neighbourhood); that gives the
    same set of pixels without computing a dilated image. When many pixels
    are above the threshold (or sparse=False) every pixel is dilated instead.
    """
    m, h, w = sm.shape
    thr = xp.asarray(thr64.astype(F32))
    eps = (1e-6 * xp.maximum(1.0, peak)).astype(F32)  # peak = max |sm| of each frame

    above = sm >= thr[:, None, None]
    b = min_distance
    above[:, :b, :] = False
    above[:, -b:, :] = False
    above[:, :, :b] = False
    above[:, :, -b:] = False
    flat = xp.flatnonzero(above.reshape(-1))

    if not sparse or flat.size > SPARSE_LIMIT * above.size:
        above &= sm >= _dilate_xp(sm, min_distance, xp) - eps[:, None, None]
        return xp.flatnonzero(above.reshape(-1))
    return _highest_nearby(sm, flat, eps, min_distance, xp)


def _highest_nearby(sm, flat, eps, min_distance, xp):
    # of the above-threshold pixels `flat` (flat indices, inside the border), keep the local maxima
    _, h, w = sm.shape
    # the border is at least as wide as the kernel, so every neighbour index stays in its frame
    values = sm.reshape(-1)
    kernel, _ = _ellipse(min_distance)
    dy, dx = np.nonzero(kernel)
    offsets = (dy - min_distance) * w + (dx - min_distance)
    # cheap necessary condition first: not below any of the 4 direct neighbours
    if flat.size:
        highest = xp.maximum(xp.maximum(values[flat - w], values[flat + w]),
                             xp.maximum(values[flat - 1], values[flat + 1]))
        flat = flat[values[flat] >= highest - eps[flat // (h * w)]]
    if flat.size:
        highest = values[flat[:, None] + xp.asarray(offsets)[None, :]].max(axis=1)
        flat = flat[values[flat] >= highest - eps[flat // (h * w)]]
    return flat


# --------------------------------------------------------------------------
# sparse stage: candidates -> prominence test -> centroid
# --------------------------------------------------------------------------


def _candidates(sm, flat, thr64, refine_radius, min_distance, xp):
    """Everything per candidate pixel that needs the smoothed images; returns host arrays.

    flat: ascending flat indices of the local-maximum pixels (by frame, row, column).
    """
    _, h, w = sm.shape
    n = int(flat.size)
    if n == 0:
        return None
    f, rem = xp.divmod(flat, h * w)
    r, c = xp.divmod(rem, w)
    values = sm.reshape(-1)
    vals = values[flat]

    R = refine_radius
    bgr = max(2 * R + 1, min_distance + 1)
    off = xp.arange(-bgr, bgr + 1)
    inner = (r >= bgr) & (r < h - bgr) & (c >= bgr) & (c < w - bgr)
    ii = xp.nonzero(inner)[0]

    # prominence above the 30th percentile of the surroundings (float32, as in detect.py)
    patches = values[flat[ii][:, None, None] + (off[:, None] * w + off[None, :])[None]]
    flat_p = patches.reshape(int(ii.size), (2 * bgr + 1) ** 2)
    k = int(round(0.30 * (flat_p.shape[1] - 1)))
    min_prom = xp.asarray((0.5 * thr64).astype(F32))
    prominent = vals[ii] - _kth(flat_p, (k,), xp)[0] >= min_prom[f[ii]]
    sel = ii[prominent]

    # centroid of the (2R+1)^2 core above its 20th percentile
    m0 = bgr - R
    core = patches[prominent][:, m0 : m0 + 2 * R + 1, m0 : m0 + 2 * R + 1]
    flat_c = core.reshape(int(sel.size), (2 * R + 1) ** 2)
    k = int(round(0.20 * (flat_c.shape[1] - 1)))
    floor = _kth(flat_c, (k,), xp)[0]
    weights = xp.maximum(core - floor[:, None, None], 0).astype(F64)
    total = weights.sum(axis=(1, 2))
    shift = xp.arange(-R, R + 1, dtype=F64)
    # where(total > 0, x / total, 0) written with arithmetic only (x * 1.0 and + 0.0 are exact)
    lit = total > 0
    safe = total + ~lit
    row = r[sel] + (weights.sum(axis=2) @ shift) / safe * lit
    col = c[sel] + (weights.sum(axis=1) @ shift) / safe * lit

    # the rare spots near the detector edge: neighbourhood with clipped indices, finished on the host
    edge = xp.nonzero(~inner)[0]
    rr = xp.clip(r[edge][:, None] + off, 0, h - 1)
    cc = xp.clip(c[edge][:, None] + off, 0, w - 1)
    edge_patches = sm[f[edge][:, None, None], rr[:, :, None], cc[:, None, :]]

    def host(a):
        return _to_host(a, xp)

    return {
        "f": host(f), "r": host(r), "c": host(c), "vals": host(vals),
        "sel": host(sel), "row": host(row).astype(F32), "col": host(col).astype(F32),
        "edge": host(edge), "edge_patches": host(edge_patches), "bgr": bgr,
    }


def _edge_spot(patch, pr, pc, value, min_prom, h, w, bgr, R):
    """detect._find_peaks step 4b for one spot near the detector edge.

    patch is the (2bgr+1)^2 neighbourhood gathered with clipped indices; its
    in-image part is cut out again here, then the arithmetic of detect.py
    (float64 prominence test, float32 centroid in absolute coordinates) is repeated.
    """
    top, left = pr - bgr, pc - bgr
    r0, r1 = max(0, pr - bgr), min(h, pr + bgr + 1)
    c0, c1 = max(0, pc - bgr), min(w, pc + bgr + 1)
    if value - _percentile(patch[r0 - top : r1 - top, c0 - left : c1 - left], 30.0) < min_prom:
        return None
    r0, r1 = max(0, pr - R), min(h, pr + R + 1)
    c0, c1 = max(0, pc - R), min(w, pc + R + 1)
    core = patch[r0 - top : r1 - top, c0 - left : c1 - left]
    weights = np.clip(core.astype(F32) - _percentile(core, 20.0), 0, None)
    total = float(weights.sum())
    if total <= 0:
        return float(pr), float(pc)
    return (
        float(weights.sum(axis=1) @ np.arange(r0, r1, dtype=F32)) / total,
        float(weights.sum(axis=0) @ np.arange(c0, c1, dtype=F32)) / total,
    )


def _assemble(cand, thr64, m, h, w, refine_radius):
    """Host side: edge spots, plateaus, per-frame sorting. Returns (flat (K,3), counts (m,))."""
    counts = np.zeros(m, dtype=np.int64)
    if cand is None:
        return np.empty((0, 3), dtype=F32), counts
    f, r, c, vals = cand["f"], cand["r"], cand["c"], cand["vals"]
    n = f.size
    P = np.empty((n, 3), dtype=F32)
    P[:, 2] = vals
    good = np.zeros(n, dtype=bool)
    P[cand["sel"], 0] = cand["row"]
    P[cand["sel"], 1] = cand["col"]
    good[cand["sel"]] = True

    for patch, j in zip(cand["edge_patches"], cand["edge"].tolist(), strict=True):
        fj = int(f[j])
        hit = _edge_spot(patch, int(r[j]), int(c[j]), float(vals[j]), 0.5 * float(thr64[fj]),
                         h, w, cand["bgr"], refine_radius)
        if hit is not None:
            P[j, :2] = hit
            good[j] = True

    # frames in which local-max pixels touch (plateaus) need the connected-component step
    plateau = ()
    if n > 1:
        gf = (f.astype(np.int64) * h + r) * w + c  # ascending
        touch = np.zeros(n, dtype=bool)
        touch[1:] = np.diff(gf) == 1
        below = np.searchsorted(gf, gf + w)
        touch |= gf[np.minimum(below, n - 1)] == gf + w
        if touch.any():
            plateau = set(np.unique(f[touch]).tolist())

    frame_ids = np.arange(m + 1)
    bounds = np.searchsorted(f, frame_ids)
    gidx = np.flatnonzero(good)
    gbounds = np.searchsorted(f[gidx], frame_ids).tolist()
    Pg = P[gidx]
    vg = np.ascontiguousarray(Pg[:, 2])
    flat = np.empty_like(Pg)
    pos = 0
    for j in range(m):
        if j in plateau:
            a, b = int(bounds[j]), int(bounds[j + 1])
            rows, cols, v = r[a:b], c[a:b], vals[a:b]
            mask = np.zeros((h, w), dtype=np.uint8)
            mask[rows, cols] = 1
            _, labels = cv2.connectedComponents(mask, connectivity=4)
            lab = labels[rows, cols]
            order = np.lexsort((-v, lab))  # by blob, brightest pixel first
            keep = order[np.r_[True, lab[order][1:] != lab[order][:-1]]]
            pk = P[a:b][keep[good[a:b][keep]]]
            k = len(pk)
            if k:
                flat[pos : pos + k] = pk[np.argsort(pk[:, 2])[::-1]]
        else:
            a, b = gbounds[j], gbounds[j + 1]
            k = b - a
            if k:
                flat[pos : pos + k] = Pg[a:b][np.argsort(vg[a:b])[::-1]]
        counts[j] = k
        pos += k
    return flat[:pos], counts


# --------------------------------------------------------------------------
# public API
# --------------------------------------------------------------------------


def _find_peaks_flat(frames, blur_sigma, min_distance, peak_threshold, refine_radius, snr,
                     xp, bf_origin, bf_radius, dense, batch):
    # -> flat (K, 3) float32: the spots of all frames, frame after frame and
    #    brightest first inside a frame; counts (n,); i0 (n,) or None
    if dense is None:
        dense = "cv2" if xp is np else "xp"
    if dense not in ("cv2", "xp"):
        raise ValueError(f'dense must be "cv2" or "xp", not {dense!r}')
    if dense == "cv2" and xp is not np:
        raise ValueError('dense="cv2" needs xp=numpy')
    if batch is None:
        batch = 32 if xp is np else 256
    n, h, w = frames.shape

    if bf_origin is not None:
        r0, c0 = (int(round(float(v))) for v in bf_origin)
        box = (slice(max(0, r0 - bf_radius), r0 + bf_radius + 1),
               slice(max(0, c0 - bf_radius), c0 + bf_radius + 1))
        i0 = np.empty(n, dtype=F32)
    else:
        i0 = None

    ksize = _blur_ksize(blur_sigma)
    by_frame = (
        dense == "cv2" and ksize > 0 and frames.dtype.kind in "iu" and frames.dtype.itemsize <= 2
        and h > 2 * min_distance and w > 2 * min_distance
    )

    buffer = np.empty((min(batch, n), h, w), dtype=F32) if by_frame else None

    flats, counts = [], []
    for a in range(0, n, batch):
        raw = frames[a : a + batch]
        if by_frame:
            sm, thr64, peak, flat, boxes = _dense_frames(
                raw, ksize, blur_sigma, peak_threshold, snr, min_distance,
                box if i0 is not None else None, buffer,
            )
            if flat.size > SPARSE_LIMIT * sm.size:
                flat = _local_maxima(sm, thr64, peak, min_distance, xp, sparse=False)
            else:
                eps = (1e-6 * np.maximum(1.0, peak)).astype(F32)
                flat = _highest_nearby(sm, flat, eps, min_distance, xp)
            if i0 is not None:
                i0[a : a + len(thr64)] = boxes.sum(axis=(1, 2))
        else:
            img, sm, thr64, peak = _dense(raw, blur_sigma, peak_threshold, snr, xp, dense == "cv2")
            flat = _local_maxima(sm, thr64, peak, min_distance, xp)
            if i0 is not None:
                i0[a : a + len(thr64)] = np.ascontiguousarray(_to_host(img[(slice(None),) + box], xp)).sum(axis=(1, 2))
        cand = _candidates(sm, flat, thr64, refine_radius, min_distance, xp)
        flat, cnt = _assemble(cand, thr64, len(thr64), h, w, refine_radius)
        flats.append(flat)
        counts.append(cnt)

    counts = np.concatenate(counts) if counts else np.zeros(0, dtype=np.int64)
    flat = np.concatenate(flats) if flats else np.empty((0, 3), dtype=F32)
    return flat, counts, i0


def find_peaks_block(
    frames,
    blur_sigma=1.0,
    min_distance=4,
    peak_threshold=5.0,
    refine_radius=3,
    snr=6.0,
    xp=np,
    bf_origin=None,
    bf_radius=4,
    dense=None,
    batch=None,
):
    """Spots of every frame of a block: detect.subtract_background + _find_peaks, batched.

    frames  : (n, rows, cols) raw detector frames (int16; numpy array or memmap slice).
    xp      : numpy or cupy.
    dense   : "cv2" (numpy only, default there) or "xp" (pure array code, default for cupy).
              The two differ only in how the Gaussian blur is computed.
    batch   : frames handled at once (memory: about 1.5 MB per frame with dense="xp").
    bf_origin, bf_radius : if bf_origin is given, also return the virtual bright-field
              sum of each background-subtracted frame in the box around it.

    Returns (peaks, counts, i0), all numpy on the host:
      peaks  (n, max_peaks, 3) float32 [row, col, value], brightest first, NaN padded
      counts (n,) number of spots per frame
      i0     (n,) float32, or None
    """
    flat, counts, i0 = _find_peaks_flat(
        frames, blur_sigma, min_distance, peak_threshold, refine_radius, snr,
        xp, bf_origin, bf_radius, dense, batch,
    )
    n = len(counts)
    peaks = np.full((n, max(1, int(counts.max(initial=0))), 3), np.nan, dtype=F32)
    starts = np.cumsum(counts) - counts
    frame_of = np.repeat(np.arange(n), counts)
    peaks[frame_of, np.arange(len(flat)) - starts[frame_of]] = flat
    return peaks, counts, i0


def process_block(args, xp=np, dense=None, batch=None, io_chunk=256):
    """One work unit of detect.process(): spots and lattice fit of a block of frames.

    Same argument tuple and the same output arrays as the per-frame reference
    detect._process_block: origin, G, n_used, resid, i0, then the detected
    spots of all frames one after another and the number of spots per frame.
    The file is mapped here and read io_chunk frames at a time; nothing else
    of it is ever in memory.
    """
    filename, dtype, offset, shape, idx, origin, G, bf_radius, kw = args
    cv2.setNumThreads(1)
    data = np.asarray(np.memmap(filename, dtype=dtype, mode="r", offset=offset, shape=shape))
    idx = np.asarray(idx, dtype=np.int64)
    kw = {**PROCESS_DEFAULTS, **kw}

    parts = []
    for a in range(0, len(idx), io_chunk):
        part = idx[a : a + io_chunk]
        if len(part) > 1 and (np.diff(part) == 1).all():
            frames = data[part[0] : part[-1] + 1]  # still the mapping; read sub-batch by sub-batch
        else:
            frames = data[part]  # at most io_chunk frames copied
        flat, counts, i0 = _find_peaks_flat(
            frames,
            kw["blur_sigma"], kw["min_distance"], kw["peak_threshold"], kw["refine_radius"], kw["snr"],
            xp, origin, bf_radius, dense, batch,
        )
        frame_of = np.repeat(np.arange(len(counts)), counts)
        o, g, used, res = fit_lattice_flat(
            flat[:, :2], flat[:, 2], frame_of, len(counts), origin, G, tol=kw["tol"], min_peaks=kw["min_peaks"]
        )
        parts.append((o.astype(F32), g.astype(F32), used.astype(np.int16), res.astype(F32), i0,
                      flat, counts.astype(np.int32)))

    del data
    if not parts:
        return (np.zeros((0, 2), F32), np.zeros((0, 2, 2), F32), np.zeros(0, np.int16),
                np.zeros(0, F32), np.zeros(0, F32), np.zeros((0, 3), F32), np.zeros(0, np.int32))
    return tuple(np.concatenate(x) for x in zip(*parts, strict=True))
