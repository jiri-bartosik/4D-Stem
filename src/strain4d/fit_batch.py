"""Vectorised multi-frame version of detect.fit_lattice (numpy only).

Fits  p = origin + h*g1 + k*g2  in many frames at once and reproduces the
scalar detect.fit_lattice frame by frame: nearest-node indexing, the wider
first-pass tolerance for rotated grains, brightest spot per node, rejection of
collinear / degenerate fits, early stop once the selection no longer changes,
and the same residual (RMS with 2n-6 degrees of freedom).

Two entry points:
  fit_lattice_batch(peaks, counts, origin, G, ...)        padded (n, P, 3) input
  fit_lattice_flat(points, values, frame, n_frames, ...)  ragged input

Both return (origin (n,2), G (n,2,2), n_used (n,), resid (n,)); frames where the
scalar function returns its NaN fit get NaN / 0 here as well.
"""

import numpy as np

__all__ = ["fit_lattice_batch", "fit_lattice_flat"]


def fit_lattice_batch(peaks, counts, origin, G, tol=3.0, min_peaks=4, n_iter=3, rot_tol=0.12):
    """Lattice fit for a block of frames given as a padded peak array.

    peaks  : (n, P, 3) [row, col, value]; frame i uses peaks[i, :counts[i]],
             sorted brightest first exactly as detect._find_peaks returns them.
    counts : (n,) number of real peaks per frame.
    origin : (2,) or (n, 2) starting origin;  G : (2, 2) or (n, 2, 2) starting lattice.
    """
    peaks = np.asarray(peaks)
    counts = np.asarray(counts, dtype=np.int64)
    n, width = peaks.shape[0], peaks.shape[1]
    real = np.arange(width)[None, :] < counts[:, None]
    frame = np.broadcast_to(np.arange(n)[:, None], (n, width))[real]
    flat = peaks[real]  # row-major: frame order, and brightest first inside a frame
    return fit_lattice_flat(flat[:, :2], flat[:, 2], frame, n, origin, G, tol, min_peaks, n_iter, rot_tol)


def fit_lattice_flat(points, values, frame, n_frames, origin, G,
                     tol=3.0, min_peaks=4, n_iter=3, rot_tol=0.12):
    """Lattice fit for many frames given as one ragged list of peaks.

    points : (M, 2) [row, col];  values : (M,) peak heights;
    frame  : (M,) non-decreasing frame number of each peak (0 .. n_frames-1);
             inside a frame the peaks must be sorted brightest first.
    """
    n = int(n_frames)
    pts = np.asarray(points, dtype=np.float64)
    fid = np.asarray(frame, dtype=np.int64)
    w2 = np.clip(np.asarray(values, dtype=np.float64), 1e-6, None)  # = (sqrt weight)^2
    w = np.sqrt(w2)
    w2 = w * w  # same rounding as the scalar code, which squares the square root
    M = pts.shape[0]
    p0, p1 = pts[:, 0].copy(), pts[:, 1].copy()

    o = np.broadcast_to(np.asarray(origin, dtype=np.float64), (n, 2)).copy()
    Gc = np.broadcast_to(np.asarray(G, dtype=np.float64), (n, 2, 2)).copy()
    half_cell = 0.45 * np.sqrt((Gc * Gc).sum(axis=2)).min(axis=1)

    out_o = np.full((n, 2), np.nan)
    out_G = np.full((n, 2, 2), np.nan)
    out_n = np.zeros(n, dtype=np.int64)
    out_res = np.full(n, np.nan)

    n_per_frame = np.bincount(fid, minlength=n) if M else np.zeros(n, dtype=np.int64)
    active = n_per_frame >= min_peaks  # still iterating
    failed = ~active                   # final answer is the NaN fit
    solved_n = np.zeros(n, dtype=np.int64)
    solved_res = np.full(n, np.nan)

    last_sel = np.zeros(M, dtype=bool)
    last_key = np.zeros(M)

    for it in range(n_iter):
        if not active.any():
            break
        pk = np.flatnonzero(active[fid])  # peaks of the frames still iterating
        f = fid[pk]
        r0 = p0[pk] - o[f, 0]
        r1 = p1[pk] - o[f, 1]
        Ginv = np.full((n, 2, 2), np.nan)
        Ginv[active] = np.linalg.inv(Gc[active])
        # hk = rel @ inv(G)   (row vector times matrix)
        hk0 = r0 * Ginv[f, 0, 0] + r1 * Ginv[f, 1, 0]
        hk1 = r0 * Ginv[f, 0, 1] + r1 * Ginv[f, 1, 1]
        h0, h1 = np.rint(hk0), np.rint(hk1)
        d0, d1 = hk0 - h0, hk1 - h1
        m0 = d0 * Gc[f, 0, 0] + d1 * Gc[f, 1, 0]
        m1 = d0 * Gc[f, 0, 1] + d1 * Gc[f, 1, 1]
        if it == 0:
            limit = np.minimum(tol + rot_tol * np.sqrt(r0 * r0 + r1 * r1), half_cell[f])
        else:
            limit = tol
        ok = np.flatnonzero(np.sqrt(m0 * m0 + m1 * m1) < limit)

        # brightest peak per lattice node: stable sort by (frame, node key); the
        # first of each group has the lowest peak index, i.e. it is the brightest
        key = h0[ok] * 4096 + h1[ok]
        f_ok = f[ok]
        order = np.lexsort((key, f_ok))
        ks, fs = key[order], f_ok[order]
        first = np.ones(order.size, dtype=bool)
        first[1:] = (fs[1:] != fs[:-1]) | (ks[1:] != ks[:-1])
        sel = ok[order[first]]          # positions inside pk, ordered by frame, then key
        sel_f, sel_key = fs[first], ks[first]
        gsel = pk[sel]                  # the same peaks as indices into the full list

        n_sel = np.bincount(sel_f, minlength=n)
        too_few = active & (n_sel < min_peaks)
        failed |= too_few
        active &= ~too_few

        cur_sel = np.zeros(M, dtype=bool)
        cur_key = np.zeros(M)
        cur_sel[gsel] = True
        cur_key[gsel] = sel_key
        if it > 0:
            # converged = same peaks with the same indices as in the previous pass
            changed = (cur_sel != last_sel) | (cur_sel & (cur_key != last_key))
            n_changed = np.bincount(fid[changed], minlength=n)
            active &= n_changed != 0    # unchanged frames keep their previous solution
        last_sel, last_key = cur_sel, cur_key
        if not active.any():
            break

        keep = active[sel_f]
        sf, g = sel_f[keep], gsel[keep]
        H0, H1 = h0[sel[keep]], h1[sel[keep]]
        cnt = np.bincount(sf, minlength=n).astype(np.float64)
        safe = np.where(cnt > 0, cnt, 1.0)

        def per_frame(x, sf=sf):
            return np.bincount(sf, weights=x, minlength=n)

        # all selected spots on one line -> lattice not determined
        e0 = H0 - (per_frame(H0) / safe)[sf]
        e1 = H1 - (per_frame(H1) / safe)[sf]
        sxx, syy, sxy = per_frame(e0 * e0), per_frame(e1 * e1), per_frame(e0 * e1)
        collinear = active & (sxx * syy - sxy * sxy < 1e-9)
        failed |= collinear
        active &= ~collinear
        if not active.any():
            break

        # weighted normal equations  (A^T W A) X = A^T W p  with A = [1, h, k]
        ww = w2[g]
        wh0, wh1 = ww * H0, ww * H1
        N = np.empty((n, 3, 3))
        N[:, 0, 0] = per_frame(ww)
        N[:, 0, 1] = N[:, 1, 0] = per_frame(wh0)
        N[:, 0, 2] = N[:, 2, 0] = per_frame(wh1)
        N[:, 1, 1] = per_frame(wh0 * H0)
        N[:, 1, 2] = N[:, 2, 1] = per_frame(wh0 * H1)
        N[:, 2, 2] = per_frame(wh1 * H1)
        q0, q1 = p0[g], p1[g]
        rhs = np.empty((n, 3, 2))
        rhs[:, 0, 0], rhs[:, 0, 1] = per_frame(ww * q0), per_frame(ww * q1)
        rhs[:, 1, 0], rhs[:, 1, 1] = per_frame(wh0 * q0), per_frame(wh0 * q1)
        rhs[:, 2, 0], rhs[:, 2, 1] = per_frame(wh1 * q0), per_frame(wh1 * q1)

        act = np.flatnonzero(active)
        X = np.linalg.solve(N[act], rhs[act])
        o[act] = X[:, 0]
        Gc[act] = X[:, 1:]

        flat_det = np.abs(Gc[act, 0, 0] * Gc[act, 1, 1] - Gc[act, 0, 1] * Gc[act, 1, 0]) < 1e-6
        bad = act[flat_det]
        failed[bad] = True
        active[bad] = False

        # residual of this solution (kept if the frame stops here or converges next pass)
        e0 = q0 - (o[sf, 0] + H0 * Gc[sf, 0, 0] + H1 * Gc[sf, 1, 0])
        e1 = q1 - (o[sf, 1] + H0 * Gc[sf, 0, 1] + H1 * Gc[sf, 1, 1])
        ss = per_frame(e0 * e0 + e1 * e1)
        solved_n[act] = n_sel[act]
        solved_res[act] = np.sqrt(ss[act] / np.maximum(1, 2 * n_sel[act] - 6))

    good = ~failed & (solved_n > 0)
    out_o[good] = o[good]
    out_G[good] = Gc[good]
    out_n[good] = solved_n[good]
    out_res[good] = solved_res[good]
    return out_o, out_G, out_n, out_res
