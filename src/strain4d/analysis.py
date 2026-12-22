"""Further outputs built on a result of detect.process() and the maps of detect.measure().

Grain map and per-grain statistics, per-reflection maps from the stored spots,
and a diagnostic (with an optional correction) of the detector's elliptical
distortion. Nothing here reads the diffraction data: everything works from
the saved result.

Coordinates are (row, col) as in detect.py.
"""

import os
from pathlib import Path

import numpy as np

from .detect import median_smooth

# --------------------------------------------------------------------------
# grains
# --------------------------------------------------------------------------


def orientation_classes(rot_deg, bin_deg=0.02, smooth_deg=0.08, prominence=0.03):
    """Split the lattice-rotation histogram at its valleys.

    A polycrystalline film has a few discrete in-plane orientations, which
    show up as separate peaks of the rotation histogram. Returns the sorted
    cut values (degrees) between neighbouring peaks; peaks lower than
    `prominence` times the highest one are ignored.
    """
    from scipy.ndimage import gaussian_filter1d
    from scipy.signal import find_peaks

    x = np.asarray(rot_deg, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.empty(0)
    edges = np.arange(x.min() - 3 * smooth_deg, x.max() + 3 * smooth_deg + bin_deg, bin_deg)
    hist = gaussian_filter1d(np.histogram(x, edges)[0].astype(np.float64), smooth_deg / bin_deg)
    peaks, _ = find_peaks(hist, prominence=prominence * hist.max())
    centres = 0.5 * (edges[:-1] + edges[1:])
    return np.array([centres[a + np.argmin(hist[a:b])] for a, b in zip(peaks[:-1], peaks[1:], strict=True)])


def segment_grains(rot_deg, valid=None, min_size=100, smooth=3, fill=True, **class_kw):
    """Grain map from the lattice rotation (maps["rot_deg"] of detect.measure).

    Scan points are classed by which peak of the rotation histogram they
    belong to (orientation_classes); a grain is a connected region of one
    class. This suits a film of grains with distinct in-plane orientations;
    a continuously bent crystal would be cut at arbitrary places, and two
    touching grains of the same orientation are not separated.

    valid    : boolean map; points outside it are treated as unknown.
    smooth   : size of the median filter applied to the rotation first (0 = none).
    min_size : regions with fewer scan points are dropped.
    fill     : give dropped / unknown points the label of the nearest grain.
    class_kw : passed to orientation_classes.

    Returns (labels, boundaries): labels int32, 0 = none, numbered from the
    largest grain down (by size before the filling step);
    boundaries bool, True where the right or lower neighbour is another grain.
    Needs scipy.
    """
    from scipy import ndimage

    rot = np.asarray(rot_deg, dtype=np.float64)
    if valid is not None:
        rot = np.where(valid, rot, np.nan)
    th = median_smooth(rot, smooth) if smooth else rot
    ok = np.isfinite(th)
    h, w = th.shape

    cls = np.where(ok, np.searchsorted(orientation_classes(th, **class_kw), th) + 1, 0)
    comp = np.zeros((h, w), dtype=np.int64)
    offset = 0
    for c in range(1, int(cls.max()) + 1):
        lab, n = ndimage.label(cls == c)
        comp[lab > 0] = lab[lab > 0] + offset
        offset += n
    comp -= 1  # unknown -> -1

    sizes = np.bincount(comp[ok & (comp >= 0)], minlength=int(comp.max()) + 1)
    keep = np.flatnonzero(sizes >= min_size)
    keep = keep[np.argsort(sizes[keep], kind="stable")[::-1]]
    remap = np.zeros(sizes.size + 1, dtype=np.int32)  # last slot: unknown (-1)
    remap[keep] = np.arange(1, keep.size + 1)
    labels = np.where(ok, remap[comp], 0).astype(np.int32)

    if fill and (labels > 0).any():
        _, (ri, ci) = ndimage.distance_transform_edt(labels == 0, return_indices=True)
        labels = labels[ri, ci]

    boundaries = np.zeros((h, w), dtype=bool)
    boundaries[:, :-1] |= labels[:, :-1] != labels[:, 1:]
    boundaries[:-1, :] |= labels[:-1, :] != labels[1:, :]
    return labels, boundaries


def grain_table(labels, maps, scan_step_nm=None):
    """One row of statistics per grain: a list of dicts in the order of the labels.

    Medians over the valid points of each grain; "spread" is a robust
    standard deviation (1.4826 * MAD) inside the grain.
    """
    rows = []
    rr, cc = np.indices(labels.shape)

    def spread(x):
        return float(1.4826 * np.median(np.abs(x - np.median(x))))

    for g in range(1, int(labels.max()) + 1):
        inside = labels == g
        m = inside & maps["valid"]
        if not m.any():
            continue
        n_all = int(inside.sum())
        row = {"grain": g, "points": n_all}
        if scan_step_nm:
            row["area_um2"] = n_all * (scan_step_nm * 1e-3) ** 2
        row.update({
            "valid_pct": 100.0 * m.sum() / n_all,
            "centre_row": float(rr[inside].mean()),
            "centre_col": float(cc[inside].mean()),
            "rot_deg": float(np.median(maps["rot_deg"][m])),
            "rot_spread_deg": spread(maps["rot_deg"][m]),
        })
        if "d1_A" in maps:
            row["d1_A"] = float(np.median(maps["d1_A"][m]))
            row["d2_A"] = float(np.median(maps["d2_A"][m]))
        row.update({
            "g1_px": float(np.median(maps["g1_px"][m])),
            "g2_px": float(np.median(maps["g2_px"][m])),
            "angle_deg": float(np.median(maps["angle_deg"][m])),
            "dd1_pct": float(np.median(maps["dd1_pct"][m])),
            "dd2_pct": float(np.median(maps["dd2_pct"][m])),
            "dd1_spread_pct": spread(maps["dd1_pct"][m]),
            "dd2_spread_pct": spread(maps["dd2_pct"][m]),
            **{key: float(np.median(maps[key][m])) for key in ("e11_pct", "e22_pct", "e12_pct") if key in maps},
            "spots": float(np.median(maps["n_peaks"][m])),
            "misfit_px": float(np.median(maps["resid"][m])),
        })
        rows.append(row)
    return rows


def print_table(rows, columns=None, digits=3):
    """Print a list of dicts (e.g. from grain_table) as an aligned text table."""
    if not rows:
        print("(empty)")
        return
    columns = list(columns or rows[0])

    def text(v):
        return f"{v:.{digits}f}" if isinstance(v, float) else str(v)

    cells = [[text(r.get(c, "")) for c in columns] for r in rows]
    widths = [max(len(c), *(len(row[k]) for row in cells)) for k, c in enumerate(columns)]
    print("  ".join(c.rjust(w) for c, w in zip(columns, widths, strict=True)))
    for row in cells:
        print("  ".join(v.rjust(w) for v, w in zip(row, widths, strict=True)))


def show_grains(labels, boundaries, background=None, scan_step_nm=None, axes=None):
    """Grain map (numbered as in grain_table) and its boundaries over a background map.

    background: any scan-shaped map, typically maps["bf"] (virtual bright field).
    Returns the two axes.
    """
    import matplotlib.pyplot as plt

    h, w = labels.shape
    if axes is None:
        _, axes = plt.subplots(1, 2, figsize=(11.5, 5.2), constrained_layout=True)
    extent = [0, w * scan_step_nm, h * scan_step_nm, 0] if scan_step_nm else [0, w, h, 0]
    unit = scan_step_nm or 1.0

    shown = np.ma.masked_equal(labels, 0)
    axes[0].imshow(shown % 20, cmap="tab20", vmin=0, vmax=19, extent=extent, interpolation="nearest")
    rr, cc = np.indices(labels.shape)
    for g in range(1, int(labels.max()) + 1):
        inside = labels == g
        axes[0].text((cc[inside].mean() + 0.5) * unit, (rr[inside].mean() + 0.5) * unit, str(g),
                     ha="center", va="center", fontsize=9, fontweight="bold")
    axes[0].set_title(f"Grains from lattice rotation ({int(labels.max())})")

    if background is not None:
        lo, hi = np.nanpercentile(background, [1, 99])
        axes[1].imshow(background, cmap="gray", vmin=lo, vmax=hi, extent=extent, interpolation="nearest")
    edge = np.zeros(labels.shape + (4,))
    edge[boundaries] = (1.0, 0.1, 0.1, 1.0)
    axes[1].imshow(edge, extent=extent, interpolation="nearest")
    axes[1].set_title("Grain boundaries")
    for ax in axes:
        ax.set_xlabel("x, nm" if scan_step_nm else "scan column")
        ax.set_ylabel("y, nm" if scan_step_nm else "scan row")
    return axes


# --------------------------------------------------------------------------
# per-reflection maps (need the spots kept by process(keep_peaks=True))
# --------------------------------------------------------------------------


def _indexed(result, tol):
    # -> hk (K, 2) float, ok (K,), position (K,) index into the result arrays, miss (K, 2) px
    if "peaks" not in result:
        raise ValueError("The result holds no spots; run process(..., keep_peaks=True).")
    peaks = np.asarray(result["peaks"])
    position = np.repeat(np.arange(len(result["peak_counts"])), result["peak_counts"])
    G = np.asarray(result["G"], dtype=np.float64)
    fitted = np.isfinite(G).all(axis=(1, 2))
    Ginv = np.full_like(G, np.nan)
    Ginv[fitted] = np.linalg.inv(G[fitted])

    rel = peaks[:, :2].astype(np.float64) - np.asarray(result["origin"], dtype=np.float64)[position]
    hk = np.einsum("ni,nij->nj", rel, Ginv[position])
    hki = np.rint(hk)
    miss = np.einsum("ni,nij->nj", hk - hki, G[position])
    ok = np.isfinite(miss).all(axis=1) & (np.hypot(miss[:, 0], miss[:, 1]) < tol)
    return np.where(ok[:, None], hki, 0.0), ok, position, miss


def index_peaks(result, tol=3.0):
    """Indices (h, k) of every stored spot, from the fitted lattice of its frame.

    Returns (hk, ok, frame): hk (K, 2) int16; ok (K,) True where the frame
    has a fitted lattice and the spot lies within tol pixels of a lattice
    node; frame (K,) the frame number (position in the scan) of each spot.
    """
    hk, ok, position, _ = _indexed(result, tol)
    return hk.astype(np.int16), ok, np.asarray(result["indices"])[position]


def reflection_maps(result, scan_shape, reflections, tol=3.0):
    """Strength of chosen reflections over the scan: {(h, k): map}.

    reflections: iterable of (h, k), e.g. [(1, 0), (0, 1), (-1, 0), (0, -1)];
    (0, 0) is the direct beam. The value is the height of the spot in the
    background-subtracted, smoothed pattern (a stand-in for its integrated
    intensity), 0 where the reflection was not detected and NaN at scan
    points that were not processed. These are virtual dark-field images
    restricted to detected spots.
    """
    hk, ok, frame = index_peaks(result, tol)
    heights = np.asarray(result["peaks"])[:, 2]
    n_total = int(result["n_frames"])
    out = {}
    for h, k in reflections:
        sel = ok & (hk[:, 0] == h) & (hk[:, 1] == k)
        m = np.full(n_total, np.nan, dtype=np.float32)
        m[np.asarray(result["indices"])] = 0.0
        np.maximum.at(m, frame[sel], heights[sel])
        out[(h, k)] = m.reshape(scan_shape)
    return out


# --------------------------------------------------------------------------
# elliptical distortion of the diffraction pattern
# --------------------------------------------------------------------------


def _valid(result, min_peaks, max_resid):
    G = np.asarray(result["G"], dtype=np.float64)
    return (np.isfinite(G).all(axis=(1, 2)) & (np.asarray(result["n_peaks"]) >= min_peaks)
            & (np.asarray(result["resid"]) <= max_resid))


def estimate_distortion(result, min_peaks=4, max_resid=0.6):
    """How far the measured lattices are, on average, from a square lattice.

    ASSUMPTION: the true reciprocal lattice is square (|g1| = |g2|, 90
    degrees), as for a cubic crystal viewed along [001]. Under it, what is
    left is a stretch of the pattern by the projector lenses: the same
    ellipse in detector axes for every grain, whatever its rotation. If the
    crystal is not square in projection, the same numbers describe the
    crystal instead, and correcting them away would be wrong.

    Returns a dict:
      U           (2, 2) symmetric stretch in detector (row, col) axes with
                  G_measured = G_true U
      stretch_pct the pattern is longer by +stretch_pct along one axis and
                  shorter by the same amount across it
      angle_deg   direction of the long axis, measured from the row axis
                  towards the column axis, in (-90, 90]
      g_px        length of the lattice vector without the distortion, pixels
    """
    G = np.asarray(result["G"], dtype=np.float64)[_valid(result, min_peaks, max_resid)]
    if len(G) == 0:
        raise ValueError("No valid frames.")
    det = np.abs(np.linalg.det(G))
    C = np.median(np.einsum("nki,nkj->nij", G, G) / det[:, None, None], axis=0)
    w, V = np.linalg.eigh(0.5 * (C + C.T))
    U = V @ np.diag(np.sqrt(w)) @ V.T
    stretch_pct, angle_deg = _ellipse(U)
    return {
        "U": U,
        "stretch_pct": stretch_pct,
        "angle_deg": angle_deg,
        "g_px": float(np.sqrt(np.median(det))),
    }


def _ellipse(U):
    # size (%) and long-axis direction (degrees from the row axis) of a symmetric stretch U
    w, V = np.linalg.eigh(0.5 * (U + U.T))
    angle = np.degrees(np.arctan2(V[1, 1], V[0, 1]))
    angle = (angle + 90.0) % 180.0 - 90.0
    return float(100 * (w[1] - w[0]) / (w[1] + w[0])), float(angle if angle > -90.0 else 90.0)


def correct_distortion(result, U):
    """Copy of result with the stretch U (from estimate_distortion) removed from every lattice.

    Use it only if the assumption of estimate_distortion holds for the
    sample. The stored spot positions and origins are left as measured, so
    index_peaks / reflection_maps need the uncorrected result.

    The copy carries the removed stretch as "distortion_U", so a corrected
    result can always be told from a measured one (see distortion_note) and
    cannot be corrected a second time by mistake.
    """
    if "distortion_U" in result:
        raise ValueError("This result has already been corrected: " + distortion_note(result))
    U = np.asarray(U, dtype=np.float64)
    out = dict(result)
    out["G"] = np.asarray(result["G"], dtype=np.float64) @ np.linalg.inv(U)
    out["distortion_U"] = U
    return out


def distortion_switch(result, remove_distortion):
    """What the switch `remove_distortion` of the notebooks does, in one place.

    remove_distortion = False: nothing happens. Returns (result, None).
    remove_distortion = True : the stretch found by estimate_distortion is
        removed from every lattice by correct_distortion. Returns
        (corrected copy, note), where note is the line of distortion_note.

    Compute the maps from the returned lattices and hand the note to whatever
    shows or saves them: plot_maps(note=), mark_figure, export_tiff(note=),
    export_csv(note=). With note=None all of these behave as before; with a
    note the figures are marked and the exports get their own file names.

    What the correction changes (measured on scans A and B): the absolute
    values, i.e. d1 and d2 by 0.2 to 0.3 % in opposite directions and the angle
    between g1 and g2 by 0.3 to 0.4 degrees. Strain and rotation relative to
    the median lattice of the scan change by at most 0.08 % and 0.06 degrees
    (0.02 % and 0.004 degrees rms), because the same stretch sits in the
    reference too and cancels to first order. So the switch matters for
    absolute spacings, hardly for relative strain maps.

    The assumption of estimate_distortion applies: only for a crystal whose
    pattern is truly square (cubic, viewed along [001]). Keep the uncorrected
    result for everything that uses the stored spots (index_peaks,
    reflection_maps, uncertainty_maps) and for saving.
    """
    if not remove_distortion:
        return result, None
    lattices = correct_distortion(result, estimate_distortion(result)["U"])
    return lattices, distortion_note(lattices)


def distortion_note(result):
    """One line saying whether correct_distortion was applied to result; None if it was not.

    Meant for figure captions, printed summaries and file names, so that
    corrected numbers never circulate without saying so.
    """
    if "distortion_U" not in result:
        return None
    stretch_pct, angle_deg = _ellipse(result["distortion_U"])
    return (f"detector distortion removed: ±{stretch_pct:.2f} % along {angle_deg:.0f}° from the row axis"
            " (assumes a square lattice)")


# --------------------------------------------------------------------------
# uncertainty and outliers
# --------------------------------------------------------------------------


def uncertainty_maps(result, scan_shape, tol=3.0, n_bins=12):
    """Standard error of every scan point, from the covariance of its lattice fit.

    How far a spot sits from its lattice node depends on its brightness, so
    that relation is first read off all spots of the scan (the typical misfit
    in n_bins brightness classes). The error of the fitted vectors of a frame
    then follows from which reflections it has and how bright they are: a
    point with few or weak spots, or with spots on one side only, gets a
    large error. The misfit contains the systematic displacement of the spots
    as well as noise, so these errors can exceed the scatter between
    neighbouring scan points (neighbour_noise).

    Neighbouring points share a part of their error, so the error of a mean
    over N points is larger than se / sqrt(N).

    Returns scan-shaped maps se_dd1_pct, se_dd2_pct, se_e11_pct, se_e22_pct,
    se_e12_pct and se_rot_deg, each for the map without "se_"; NaN where no
    lattice was fitted.
    Needs the spots kept by process(keep_peaks=True).
    """
    hk, ok, position, miss = _indexed(result, tol)
    n = len(result["peak_counts"])
    # the brightest spot of each node (spots are stored brightest first inside a frame)
    key = position * (1 << 24) + (hk[:, 0].astype(np.int64) + 2048) * 4096 + (hk[:, 1].astype(np.int64) + 2048)
    used = np.zeros(len(key), dtype=bool)
    used[np.unique(np.where(ok, key, -1), return_index=True)[1]] = True
    used &= ok

    f = position[used]
    a = np.column_stack([np.ones(f.size), hk[used]])
    w = np.clip(np.asarray(result["peaks"])[used, 2].astype(np.float64), 1e-6, None)  # weight of the fit

    def accumulate(weight):
        out = np.zeros((n, 3, 3))
        for i in range(3):
            for j in range(i, 3):
                out[:, i, j] = out[:, j, i] = np.bincount(f, weights=weight * a[:, i] * a[:, j], minlength=n)
        return out

    M = accumulate(w)
    G = np.asarray(result["G"], dtype=np.float64)
    good = np.isfinite(G).all(axis=(1, 2)) & (np.abs(np.linalg.det(M)) > 1e-9)
    Mi = np.full((n, 3, 3), np.nan)
    Mi[good] = np.linalg.inv(M[good])

    # misfit variance (one coordinate) as a function of spot brightness. A spot
    # that dominates its fit pulls the lattice towards itself, which hides part
    # of its own error: divide by (1 - leverage). Medians keep stray spots out
    # (for two coordinates the squared misfit / 2 has median = variance * ln 2).
    leverage = w * np.einsum("ni,nij,nj->n", a, Mi[f], a)
    fine = good[f] & (leverage < 0.9)
    r2 = 0.5 * (miss[used] ** 2).sum(axis=1) / np.clip(1.0 - leverage, 0.1, None)
    logw = np.log(w)
    if fine.any():
        edges = np.quantile(logw[fine], np.linspace(0, 1, n_bins + 1))
        which = np.clip(np.searchsorted(edges, logw, side="right") - 1, 0, n_bins - 1)
        # few spots or many equally bright ones leave some classes empty
        classes = [members for members in (fine & (which == b) for b in range(n_bins)) if members.any()]
        centre = np.array([np.median(logw[members]) for members in classes])
        var = np.array([np.median(r2[members]) for members in classes]) / np.log(2.0)
        s2 = np.interp(logw, centre, var)
    else:
        s2 = np.full(logw.size, np.nan)

    C = Mi @ accumulate(w * w * s2) @ Mi
    with np.errstate(invalid="ignore"):
        rel = np.sqrt(C[:, [1, 2], [1, 2]]) / np.linalg.norm(G, axis=2)  # relative error of |g1|, |g2|
        # errors of G carried over to the crystal axes of the strain tensor (rows of Q: along g1, across it)
        e1 = G[:, 0] / np.linalg.norm(G[:, 0], axis=1, keepdims=True)
    Q = np.stack([e1, np.stack([-e1[:, 1], e1[:, 0]], axis=1)], axis=1)
    H = np.full_like(G, np.nan)
    H[good] = np.linalg.inv(G[good] @ Q[good].transpose(0, 2, 1))
    strain = np.sqrt((H @ C[:, 1:, 1:] @ H.transpose(0, 2, 1))[:, [0, 1], [0, 1]])

    def on_grid(values):
        full = np.full(int(result["n_frames"]), np.nan)
        full[np.asarray(result["indices"])] = values
        return full.reshape(scan_shape)

    both = 0.5 * np.hypot(strain[:, 0], strain[:, 1])
    return {
        "se_dd1_pct": on_grid(100 * rel[:, 0]),
        "se_dd2_pct": on_grid(100 * rel[:, 1]),
        "se_e11_pct": on_grid(100 * strain[:, 0]),
        "se_e22_pct": on_grid(100 * strain[:, 1]),
        "se_e12_pct": on_grid(100 * both),
        "se_rot_deg": on_grid(np.degrees(both)),
    }


def neighbour_noise(scan_map):
    """Robust noise of one scan point, from differences between neighbouring points.

    Measures repeatability only: an error shared by neighbours cancels.
    """
    m = np.asarray(scan_map, dtype=np.float64)
    d = np.concatenate([(m[:, 1:] - m[:, :-1]).ravel(), (m[1:] - m[:-1]).ravel()])
    d = d[np.isfinite(d)]
    return float(1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2))


def flag_outliers(scan_maps, n_sigma=6.0, size=5):
    """Scan points that stand out from their surroundings in any of the given maps.

    A point is flagged when it differs from the median of its size x size
    neighbourhood by more than n_sigma times the neighbour noise of that map.
    They are more frequent near grain boundaries, where two lattices overlap,
    and next to points without a valid fit.
    """
    flag = np.zeros(np.shape(scan_maps[0]), dtype=bool)
    for m in scan_maps:
        m = np.asarray(m, dtype=np.float64)
        with np.errstate(invalid="ignore"):
            flag |= np.nan_to_num(np.abs(m - median_smooth(m, size)) / neighbour_noise(m)) > n_sigma
    return flag


# --------------------------------------------------------------------------
# export
# --------------------------------------------------------------------------


def _marked_path(path, note):
    # exports of corrected values get their own name, so they never replace the measured ones
    if not note:
        return path
    path = Path(path)
    return path.with_name(path.stem + "_undistorted" + path.suffix)


def export_tiff(path, maps, keys, scan_step_nm=None, note=None):
    """Chosen maps as one 32-bit float TIFF stack (ImageJ / Fiji layout). Needs tifffile.

    NaN marks points without a trustworthy fit; the slice labels are the map
    names and, with scan_step_nm, the pixel size is stored in nm.

    note: the note of distortion_switch. If given, the file name gets the
    suffix "_undistorted" and the note is stored in the file (ImageJ: Image >
    Show Info). Returns the path actually written.
    """
    import tifffile

    keys = [keys] if isinstance(keys, str) else list(keys)
    missing = [k for k in keys if k not in maps]
    if missing:
        raise KeyError(f"no map named {', '.join(missing)}; there are: {', '.join(maps)}")
    path = _marked_path(path, note)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    stack = np.stack([np.asarray(maps[k], dtype=np.float32) for k in keys])
    meta = {"axes": "ZYX", "Labels": keys}
    if note:
        meta["Info"] = note
    kw = {}
    if scan_step_nm:
        meta["unit"] = "nm"
        kw["resolution"] = (1.0 / scan_step_nm, 1.0 / scan_step_nm)
    tifffile.imwrite(path, stack, imagej=True, metadata=meta, **kw)
    return path


def export_csv(path, rows, note=None):
    """A table (list of dicts, e.g. from grain_table) as a CSV file.

    note: the note of distortion_switch. If given, the file name gets the
    suffix "_undistorted" and every row a last column "note" with the text.
    Numbers are written with 6 significant digits.
    Returns the path actually written.
    """
    import csv

    path = _marked_path(path, note)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if note:
        rows = [{**row, "note": note} for row in rows]
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in row.items()})
    return path
