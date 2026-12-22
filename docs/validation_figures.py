"""Numbers and figures for docs/validation.md.

Run from the project root:  .venv/bin/python docs/validation_figures.py   (about 20 s)

Needs the two real scans and the two SAED images in data/ and their saved results in
results/*_lattice.npz. These files are not part of the repository, so the script does
not run on a fresh clone or on the synthetic sample. It reads only the headers of the
scans, never a diffraction pattern. Figures go to docs/img/validation/, numbers are
printed.
"""

import struct
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mrcfile
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from strain4d.analysis import distortion_switch, flag_outliers, index_peaks, neighbour_noise, uncertainty_maps
from strain4d.detect import load_result, measure
from strain4d.io import load4dmrc

ROOT = Path(__file__).resolve().parent.parent

OUT = ROOT / "docs" / "img" / "validation"
FILES = {
    "A": ROOT / "data" / "scan_a.mrc",
    "B": ROOT / "data" / "scan_b.mrc",
}
SAED = ("saed_1", "saed_2")
STRAIN_KEYS = ("e11_pct", "e22_pct", "e12_pct", "rot_deg")

# scan A is blue and scan B orange in every figure; text and axes dark grey
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e3e3e3"
COLOUR = {"A": BLUE, "B": ORANGE}
DIVERGING = LinearSegmentedColormap.from_list("blue_red", ["#0f4a96", "#257de0", "#efefef", "#ec4647", "#9d1f20"])
DIVERGING.set_bad("#b9b9b9")

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "axes.linewidth": 0.6, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.labelcolor": INK, "ytick.labelcolor": INK, "axes.spines.top": False, "axes.spines.right": False,
    "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False, "savefig.dpi": 160, "figure.dpi": 100,
})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  -> {(OUT / name).relative_to(ROOT)}")


def scan_map(ax, image, title, step_nm, cmap, norm=None, vmin=None, vmax=None, label=None):
    n = image.shape[0]
    extent = [0, n * step_nm / 1000, n * step_nm / 1000, 0]
    im = ax.imshow(image, cmap=cmap, norm=norm, vmin=vmin, vmax=vmax, extent=extent, interpolation="nearest")
    ax.set_title(title)
    ax.set_xlabel("x, µm")
    ax.set_ylabel("y, µm")
    for side in ("top", "right"):
        ax.spines[side].set_visible(True)
    if label is not None:
        ax.figure.colorbar(im, ax=ax, shrink=0.82, pad=0.02).set_label(label)


def strain_norm(image, valid):
    """Diverging colour scale around zero, clipped at the 99th percentile of the valid points."""
    limit = np.percentile(np.abs(image[valid]), 99)
    return TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)


# --------------------------------------------------------------------------
# inputs
# --------------------------------------------------------------------------


def header_records(path, n_frames):
    """Pixel size, field of view, scan rotation and camera length from three records of the extended header."""
    with mrcfile.mmap(path, permissive=True) as mrc:
        header = mrc.extended_header
        size = struct.unpack_from("<i", np.asarray(header[:4]).tobytes(), 0)[0]
        records = []
        for k in (0, n_frames // 2, n_frames - 1):
            record = np.asarray(header[k * size:(k + 1) * size]).tobytes()
            records.append([struct.unpack_from("<d", record, offset)[0] for offset in (156, 603, 768, 301)])
    return records


def load(name):
    data = load4dmrc(FILES[name])
    cal, shape, n_frames = data.calibration(), data.scan_shape, data.n_frames
    data.close()
    result = load_result(ROOT / "results" / f"scan_{name.lower()}_lattice.npz")
    return {"name": name, "cal": cal, "shape": shape, "records": header_records(FILES[name], n_frames),
            "result": result, "maps": measure(result, shape, cal["dq_nm"])}


def indexed_spots(result, tol=3.0):
    """Stored spots with their indices: (hk, ok, position, miss, node); miss = spot minus lattice node, px."""
    hk, ok, _ = index_peaks(result, tol)
    position = np.repeat(np.arange(len(result["peak_counts"])), result["peak_counts"])
    G = np.asarray(result["G"], dtype=np.float64)[position]
    origin = np.asarray(result["origin"], dtype=np.float64)[position]
    node = np.einsum("ni,nij->nj", hk.astype(np.float64), G)
    rel = np.asarray(result["peaks"])[:, :2].astype(np.float64) - origin
    return hk, ok, position, rel - node, node


# --------------------------------------------------------------------------
# 1. headers and calibration
# --------------------------------------------------------------------------


def check_headers(scans):
    print("\n== headers ==")
    for s in scans.values():
        c = s["cal"]
        print(f"{s['name']}: dq = {c['dq_nm']:.5f} nm^-1/px, camera length {c['camera_length_mm']:.0f} mm, "
              f"scan step {c['scan_step_nm']:.3f} nm, scan rotation {c['scan_rotation_deg']:.1f} deg, "
              f"dq x camera length = {c['dq_nm'] * c['camera_length_mm']:.3f}")
        same = all(np.allclose(r, s["records"][0], rtol=1e-12) for r in s["records"])
        print(f"   first / middle / last header record identical: {same}")
    a, b = (s["cal"]["dq_nm"] * s["cal"]["camera_length_mm"] for s in scans.values())
    print(f"ratio of dq x camera length between the scans: {a / b:.4f}")


# --------------------------------------------------------------------------
# 2. quality of the fits, plausibility
# --------------------------------------------------------------------------


def check_quality(scans):
    print("\n== fit quality ==")
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.3), constrained_layout=True)
    for s in scans.values():
        r, m, colour, label = s["result"], s["maps"], COLOUR[s["name"]], f"scan {s['name']}"
        fitted, valid = r["n_peaks"] > 0, m["valid"]
        few = np.isin(r["n_peaks"], (4, 5)).mean()
        print(f"{s['name']}: fitted {100 * fitted.mean():.2f} %, valid {100 * valid.mean():.2f} %, "
              f"median spots {np.median(r['n_peaks'][fitted]):.0f}, 4 or 5 spots {100 * few:.1f} %, "
              f"median misfit {np.nanmedian(r['resid']):.3f} px")
        for key in STRAIN_KEYS:
            print(f"   {key}: median {np.median(m[key][valid]):+.4f}, standard deviation {np.std(m[key][valid]):.3f}")
        counts = np.bincount(r["n_peaks"][fitted], minlength=30)[:30] / fitted.size
        axes[0].step(np.arange(30), 100 * counts, where="mid", color=colour, lw=1.8, label=label)
        hist, edges = np.histogram(r["resid"][fitted], bins=np.linspace(0, 1.2, 61))
        axes[1].step(edges[:-1], 100 * hist / fitted.size, where="post", color=colour, lw=1.8, label=label)

        largest = np.fmax(np.abs(m["dd1_pct"]), np.abs(m["dd2_pct"]))
        big, huge = (valid & (largest > limit) for limit in (3, 5))
        s["outliers"] = flag_outliers([m[k] for k in STRAIN_KEYS]) & valid
        print(f"   valid points with |dd| > 3 %: {big.sum()} ({100 * big.sum() / valid.sum():.3f} %), "
              f"> 5 %: {huge.sum()}; "
              f"outliers (6 sigma from their surroundings): {100 * s['outliers'].sum() / valid.sum():.2f} %")
        for key in ("dd1_pct", "dd2_pct"):
            row, col = np.unravel_index(np.nanargmax(np.where(valid, np.abs(m[key]), 0)), valid.shape)
            print(f"   {key}: {np.nanmin(m[key]):+.2f} to {np.nanmax(m[key]):+.2f} %, "
                  f"largest at row {row}, column {col}")
    axes[0].set_xlabel("spots used in the fit")
    axes[0].set_ylabel("share of patterns, %")
    axes[0].set_title("Spots per pattern")
    axes[1].set_xlabel("misfit, px")
    axes[1].set_title("Misfit of the lattice fit")
    for ax, limit, dx, text in ((axes[0], 4, 0.3, "limit: 4 spots"), (axes[1], 0.6, 0.02, "limit: 0.6 px")):
        ax.axvline(limit, color=MUTED, lw=0.8)
        ax.text(limit + dx, ax.get_ylim()[1] * 0.93, text, color=MUTED, fontsize=8)
        ax.grid(axis="y")
        ax.set_axisbelow(True)
        ax.legend(loc="center right")
    save(fig, "fit_quality.png")

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2), constrained_layout=True)
    for ax, s in zip(axes, scans.values(), strict=True):
        m, step = s["maps"], s["cal"]["scan_step_nm"]
        lo, hi = np.percentile(m["bf"], [1, 99])
        scan_map(ax, m["bf"], f"Scan {s['name']}", step, "gray", vmin=lo, vmax=hi)
        n, k = m["bf"].shape[0], step / 1000
        for mask, colour, label in ((~m["valid"], ORANGE, "invalid point"), (s["outliers"], BLUE, "outlier")):
            rr, cc = np.nonzero(mask)
            ax.scatter((cc + 0.5) * k, (rr + 0.5) * k, s=2.2, color=colour, linewidths=0,
                       label=f"{label} ({100 * mask.sum() / mask.size:.1f} %)")
        ax.set_xlim(0, n * k)
        ax.set_ylim(n * k, 0)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, markerscale=4, handletextpad=0.2)
    save(fig, "valid_points.png")


# --------------------------------------------------------------------------
# 3. spot displacement against brightness
# --------------------------------------------------------------------------


def check_spot_bias(scans):
    print("\n== radial displacement of the spots against brightness ==")
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4), constrained_layout=True, sharey=True)
    for s in scans.values():
        r = s["result"]
        hk, ok, position, miss, node = indexed_spots(r)
        valid = s["maps"]["valid"].ravel()[np.asarray(r["indices"])][position]
        with np.errstate(invalid="ignore", divide="ignore"):
            radial = (miss * node).sum(axis=1) / np.hypot(node[:, 0], node[:, 1])
        height = np.asarray(r["peaks"])[:, 2].astype(np.float64)
        first = np.abs(hk).sum(axis=1) == 1
        second = (np.abs(hk[:, 0]) == 1) & (np.abs(hk[:, 1]) == 1)
        orders = (("first order, (±1, 0) and (0, ±1)", first), ("diagonal, (±1, ±1)", second))
        for ax, (label, sel) in zip(axes, orders, strict=True):
            sel = sel & ok & valid
            h, shift = height[sel], radial[sel]
            edges = np.quantile(h, np.linspace(0, 1, 11))
            which = np.clip(np.searchsorted(edges, h, side="right") - 1, 0, 9)
            tenths = [which == b for b in range(10)]
            x = np.array([np.median(h[t]) for t in tenths])
            y = np.array([np.mean(shift[t]) for t in tenths])
            err = np.array([np.std(shift[t]) / np.sqrt(t.sum()) for t in tenths])
            ax.plot(x, y, color=COLOUR[s["name"]], lw=1.8, marker="o", ms=4.5, mec="white", mew=0.8,
                    label=f"scan {s['name']}")
            ax.set_title(label)
            print(f"{s['name']} {label}: weakest tenth {y[0]:+.3f} px (height {x[0]:.0f}), "
                  f"brightest {y[-1]:+.3f} px (height {x[-1]:.0f}), "
                  f"standard error up to {err.max():.4f} px, {sel.sum()} spots")
            print(f"   by tenths of brightness: {' '.join(f'{v:+.3f}' for v in y)}")
    for ax in axes:
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_xscale("log")
        ax.set_xlabel("spot height (brightness), counts")
        ax.grid(axis="y")
        ax.set_axisbelow(True)
        ax.legend(loc="lower right")
    axes[0].set_ylabel("displacement from the lattice node,\naway from the direct beam, px")
    save(fig, "spot_displacement.png")


# --------------------------------------------------------------------------
# 4. two independent halves of the reflections
# --------------------------------------------------------------------------


def half_fits(result, seed=0, min_peaks=4):
    """The lattice of every pattern fitted separately through two random halves of its spots."""
    hk, ok, position, _, _ = indexed_spots(result)
    n = len(result["peak_counts"])
    # the brightest spot of each node, as in the fit itself
    key = position * (1 << 24) + (hk[:, 0].astype(np.int64) + 2048) * 4096 + (hk[:, 1].astype(np.int64) + 2048)
    used = np.zeros(len(key), dtype=bool)
    used[np.unique(np.where(ok, key, -1), return_index=True)[1]] = True
    used &= ok
    half = np.random.default_rng(seed).integers(0, 2, len(key))
    peaks = np.asarray(result["peaks"]).astype(np.float64)
    out = []
    for h in (0, 1):
        sel = used & (half == h)
        f, a = position[sel], np.column_stack([np.ones(sel.sum()), hk[sel]])
        w, p = np.clip(peaks[sel, 2], 1e-6, None), peaks[sel, :2]
        M, B = np.zeros((n, 3, 3)), np.zeros((n, 3, 2))
        for i in range(3):
            for j in range(3):
                M[:, i, j] = np.bincount(f, weights=w * a[:, i] * a[:, j], minlength=n)
            for j in range(2):
                B[:, i, j] = np.bincount(f, weights=w * a[:, i] * p[:, j], minlength=n)
        count = np.bincount(f, minlength=n)
        good = (count >= min_peaks) & (np.abs(np.linalg.det(M)) > 1e-6 * np.abs(M[:, 0, 0]) ** 3 + 1e-12)
        X = np.full((n, 3, 2), np.nan)
        X[good] = np.linalg.solve(M[good], B[good])
        res = p - np.einsum("ni,nij->nj", a, X[f])
        resid = np.sqrt(np.bincount(f, weights=(res ** 2).sum(axis=1), minlength=n) / np.maximum(1, 2 * count - 6))
        out.append({"G": X[:, 1:], "origin": X[:, 0], "n_peaks": np.where(good, count, 0),
                    "resid": np.where(good, resid, np.nan), "i0": result["i0"], "indices": result["indices"],
                    "n_frames": result["n_frames"]})
    return out


def block_means(image, mask, size=8):
    """Means over size x size scan points; NaN where less than half of the block is in the mask."""
    rows, cols = image.shape
    tiles = np.where(mask, image, np.nan).reshape(rows // size, size, cols // size, size)
    filled = np.isfinite(tiles).sum(axis=(1, 3))
    return np.where(filled >= size * size // 2, np.nansum(tiles, axis=(1, 3)) / np.maximum(filled, 1), np.nan)


def check_split_half(scans):
    print("\n== two halves of the reflections ==")
    for s in scans.values():
        maps, valid = s["maps"], s["maps"]["valid"]
        splits = []
        for seed in (0, 1, 2):
            a, b = (measure(h, s["shape"], s["cal"]["dq_nm"], max_resid=np.inf) for h in half_fits(s["result"], seed))
            splits.append((a, b, a["valid"] & b["valid"] & valid))
        a, b, both = splits[0]
        s["halves"], s["both"], s["r"] = (a, b), both, {}
        print(f"{s['name']}: points with at least 4 spots in both halves: {100 * both.mean():.1f} %")
        se = uncertainty_maps(s["result"], s["shape"])
        for key, se_key in zip(STRAIN_KEYS, ("se_e11_pct", "se_e22_pct", "se_e12_pct", "se_rot_deg"), strict=True):
            x, y = a[key][both], b[key][both]
            r = s["r"][key] = np.corrcoef(x, y)[0, 1]
            # robust spread of the difference; the error of the full fit is about half the difference of the halves
            diff = 1.4826 * np.median(np.abs((x - y) - np.median(x - y)))
            every = [np.corrcoef(p[key][m], q[key][m])[0, 1] for p, q, m in splits]
            print(f"   {key:7s} correlation of the halves {r:.3f} "
                  f"(three splits: {min(every):.3f} to {max(every):.3f}); error of one point: "
                  f"from the halves {diff / 2:.3f}, from neighbours {neighbour_noise(maps[key]):.3f}, "
                  f"from the fit {np.nanmedian(se[se_key][valid]):.3f}; "
                  f"standard deviation of the map {np.std(maps[key][valid]):.3f}")
            block_a, block_b = block_means(a[key], both), block_means(b[key], both)
            fine = np.isfinite(block_a) & np.isfinite(block_b)
            r_blocks = np.corrcoef(block_a[fine], block_b[fine])[0, 1]
            print(f"           averaged over 8 x 8 points: correlation {r_blocks:.3f} "
                  f"({fine.sum()} blocks of {fine.size})")

    fig, axes = plt.subplots(2, 4, figsize=(13.5, 6.6), constrained_layout=True)
    for row, s in zip(axes, scans.values(), strict=True):
        maps, both, step = s["maps"], s["both"], s["cal"]["scan_step_nm"]
        for k, (key, label, unit) in enumerate((("e11_pct", "ε11", "%"), ("rot_deg", "rotation", "°"))):
            norm = strain_norm(maps[key], maps["valid"])
            for j, half in enumerate(s["halves"]):
                title = f"{s['name']}: {label}, half {j + 1}"
                scan_map(row[2 * k + j], np.where(both, half[key], np.nan), title, step, DIVERGING,
                         norm=norm, label=unit if j == 1 else None)
            ax = row[2 * k + 1]
            ax.text(0.02, 0.03, f"correlation of the halves: {s['r'][key]:.2f}", transform=ax.transAxes, fontsize=9,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 2.5})
    save(fig, "split_halves.png")


# --------------------------------------------------------------------------
# 5. effect of the distortion correction on relative strain
# --------------------------------------------------------------------------


def check_distortion(scans):
    print("\n== distortion correction and relative strain ==")
    fig, axes = plt.subplots(2, 3, figsize=(11.2, 6.6), constrained_layout=True)
    for row, s in zip(axes, scans.values(), strict=True):
        name, off, step, valid = s["name"], s["maps"], s["cal"]["scan_step_nm"], s["maps"]["valid"]
        lattices, note = distortion_switch(s["result"], True)
        on = measure(lattices, s["shape"], s["cal"]["dq_nm"])
        print(f"{name}: {note}")
        for key in ("d1_A", "d2_A", "angle_deg", *STRAIN_KEYS):
            d = (on[key] - off[key])[valid]
            print(f"   {key:9s} median {np.median(off[key][valid]):9.4f} -> {np.median(on[key][valid]):9.4f}; "
                  f"change rms {np.sqrt(np.mean(d ** 2)):.4f}, largest {np.abs(d).max():.4f}")
        norm = strain_norm(off["e11_pct"], valid)
        scan_map(row[0], off["e11_pct"], f"Scan {name}: ε11, no correction", step, DIVERGING, norm=norm)
        scan_map(row[1], on["e11_pct"], f"Scan {name}: ε11, corrected", step, DIVERGING, norm=norm)
        scan_map(row[2], on["e11_pct"] - off["e11_pct"], f"Scan {name}: difference (same scale)", step, DIVERGING,
                 norm=norm, label="%")
    save(fig, "distortion_correction.png")


# --------------------------------------------------------------------------
# 6. the SAED images against the calibration of the scans
# --------------------------------------------------------------------------


def longest_bright_run(strip):
    """(length, row, first column) of the longest horizontal run of True."""
    best = (0, 0, 0)
    for r, line in enumerate(strip):
        edges = np.flatnonzero(np.diff(np.concatenate([[0], line.astype(np.int8), [0]])))
        for a, b in zip(edges[::2], edges[1::2], strict=True):
            if b - a > best[0]:
                best = (b - a, r, a)
    return best


def check_saed(scans):
    import cv2
    import tifffile

    print("\n== SAED ==")
    for name in SAED:
        img = tifffile.imread(ROOT / "data" / f"{name}.tif")[..., :3].mean(axis=-1)
        # scale bar: the longest horizontal run of bright pixels in the bottom strip of the image
        length, _, _ = longest_bright_run(img[560:] > 60)
        bar_px = length - 2  # the end ticks are 2 px wide: distance between their centres, good to +-1 px
        px = 5.0 / bar_px  # nm^-1 per pixel
        body = cv2.GaussianBlur(img[:550].astype(np.float32), (0, 0), 2.0)
        rr, cc = np.nonzero((body == cv2.dilate(body, np.ones((15, 15), np.uint8))) & (body > 20))
        height = body[rr, cc]
        pts = np.column_stack([rr, cc]).astype(float)
        centre = pts[np.argmin(np.hypot(rr - 300, cc - 300))]
        dist = np.hypot(*(pts - centre).T)
        strong = (height > 0.6 * height.max()) & (dist > 5)
        weak = (height <= 0.6 * height.max()) & (dist > 5) & (dist < dist[strong].min())
        near = np.sort(dist[strong])
        ring = near[near < 1.05 * near[0]]
        q = ring.mean()  # pixels; d = 10 / (q * nm^-1 per pixel) in angstrom
        d, d_low, d_high = (10 * bar / (5.0 * q) for bar in (bar_px, bar_px - 1, bar_px + 1))
        print(f"{name}: scale bar 5 nm^-1 = {bar_px} px (+-1), direct beam ({centre[0]:.0f}, {centre[1]:.0f})")
        print(f"   strong spots at {np.round(near[:8], 1).tolist()} px; nearest group: {ring.size} spots, "
              f"{q:.1f} px = {q * px:.3f} nm^-1, d = {d:.3f} A ({d_low:.3f} to {d_high:.3f} A from the scale bar)")
        rest = near[ring.size:]
        if rest.size:
            second = rest[rest < 1.05 * rest[0]]
            print(f"   next group: {second.size} spots, {second.mean():.1f} px, d = {10 / (second.mean() * px):.3f} A, "
                  f"ratio of distances {second.mean() / q:.3f}")
        print(f"   weak spots inside the nearest strong ones, in units of their distance: "
              f"{np.round(np.sort(dist[weak]) / q, 2).tolist()}")
    for s in scans.values():
        g1, g2 = np.nanmedian(s["maps"]["g1_px"]), np.nanmedian(s["maps"]["g2_px"])
        dq = s["cal"]["dq_nm"]
        print(f"{s['name']}: |g1|, |g2| = {g1:.2f}, {g2:.2f} px = {g1 * dq:.3f}, {g2 * dq:.3f} nm^-1")


# --------------------------------------------------------------------------
# 7. timing figure; the numbers are entered by hand from the benchmark runs
# --------------------------------------------------------------------------

# full run of scan A (65,536 patterns), file in the page cache, seconds; every run of docs/benchmark.py made on
# 1 Dec 2026 (evening), including the ones disturbed by other programs on the laptop
FULL_RUN = {1: (26.03, 27.26, 35.88, 28.66), 2: (14.18, 14.46, 37.28, 14.85), 3: (20.58, 18.57, 15.79),
            4: (19.05, 16.37, 25.58, 35.63, 19.53)}
EARLIER = {1: 24.5, 2: 14.2, 4: 13.4}  # same code and file, earlier the same day
# one core, 4096 patterns (1.67 s, 408 us per pattern), cProfile: own time of each step, seconds
PROFILE = [("copy, subtract, compare in the loop", 0.449), ("sorting rows (row medians)", 0.398),
           ("smoothing (OpenCV)", 0.319), ("candidates, prominence, centroid", 0.196),
           ("threshold, pixels above it", 0.127), ("sorting a sample (noise estimate)", 0.058),
           ("lattice fit", 0.035), ("other", 0.090)]


def timing_figure():
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.5), constrained_layout=True)
    ax = axes[0]
    jobs = sorted(FULL_RUN)
    for j in jobs:
        ax.scatter([j] * len(FULL_RUN[j]), FULL_RUN[j], s=26, color=BLUE, edgecolors="white", linewidths=0.8, zorder=3)
    ax.plot(jobs, [min(FULL_RUN[j]) for j in jobs], color=BLUE, lw=1.8, label="evening: all runs, line = fastest")
    ax.plot(list(EARLIER), list(EARLIER.values()), color=MUTED, lw=1.8, marker="s", ms=4.5, mec="white", mew=0.8,
            label="earlier the same day")
    ax.set_xticks(jobs)
    ax.set_ylim(0, None)
    ax.set_xlabel("processes")
    ax.set_ylabel("full run of scan A, s")
    ax.set_title("Full run (file in the page cache)")
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.legend(loc="lower right")

    ax = axes[1]
    total = sum(v for _, v in PROFILE)
    share = [100 * v / total for _, v in PROFILE][::-1]
    ax.barh([n for n, _ in PROFILE][::-1], share, color=BLUE, height=0.62)
    for y, v in enumerate(share):
        ax.text(v + 0.8, y, f"{v:.0f}%", va="center", fontsize=8)
    ax.set_xlim(0, max(share) * 1.18)
    ax.set_xlabel("share of the time of one core, %")
    ax.set_title("Where the time goes")
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    save(fig, "timing.png")


def main():
    needed = [*FILES.values(), *(ROOT / "data" / f"{n}.tif" for n in SAED),
              *(ROOT / "results" / f"scan_{n.lower()}_lattice.npz" for n in FILES)]
    missing = [str(p.relative_to(ROOT)) for p in needed if not p.exists()]
    if missing:
        sys.exit("This script needs the real scans and their saved results; missing:\n  " + "\n  ".join(missing))
    timing_figure()
    scans = {name: load(name) for name in FILES}
    check_headers(scans)
    check_quality(scans)
    check_spot_bias(scans)
    check_split_half(scans)
    check_distortion(scans)
    check_saed(scans)


if __name__ == "__main__":
    main()
