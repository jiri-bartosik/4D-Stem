"""Synthetic diffraction patterns with a known strain, shared by the tests."""

import numpy as np

ORIGIN = np.array([120.3, 118.6])
G_REF = np.array([[21.4, 23.0], [-23.9, 21.4]])  # rows g1, g2 (row, col), ~32 px
SCAN = (10, 20)  # 200 frames
N_REF = 150  # first 150 frames unstrained, the rest strained


def rotation(angle):
    return np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])


def true_deformation():
    """Real-space deformation gradient F in detector (row, col) axes."""
    strain = np.array([[0.010, 0.002], [0.002, -0.005]])
    return rotation(np.radians(0.3)) @ (np.eye(2) + strain)


def crystal_frame(F, G_ref):
    """What measure() must return for the deformation F = R U: the stretch U - 1 in
    the crystal axes (e1 along g1, e2 = e1 turned by 90 degrees) and the angle of R."""
    W, sv, Vt = np.linalg.svd(F)
    rot, U = W @ Vt, Vt.T @ np.diag(sv) @ Vt
    e1 = G_ref[0] / np.linalg.norm(G_ref[0])
    Q = np.stack([e1, [-e1[1], e1[0]]])
    Uc = Q @ U @ Q.T
    return {
        "e11_pct": 100 * (Uc[0, 0] - 1),
        "e22_pct": 100 * (Uc[1, 1] - 1),
        "e12_pct": 100 * Uc[0, 1],
        "rot_deg": np.degrees(np.arctan2(rot[1, 0], rot[0, 0])),
    }


def lattices():
    """Per-frame G: reciprocal vectors transform as g = F^-T g0, i.e. rows G = G_ref F^-1."""
    G_strained = G_REF @ np.linalg.inv(true_deformation())
    n = SCAN[0] * SCAN[1]
    return np.array([G_REF if i < N_REF else G_strained for i in range(n)])


def as_result(G):
    """The given lattices in the form process() returns them."""
    n = len(G)
    return {"indices": np.arange(n), "n_frames": n, "G": np.asarray(G), "origin": np.zeros((n, 2)),
            "n_peaks": np.full(n, 9), "resid": np.zeros(n), "i0": np.ones(n)}


def synthetic_frames(rng, n_frames=None):
    """int16 frames: Gaussian spots, randomly missing reflections, noise, row banding.

    n_frames: only the first n_frames of the scan (default: all of SCAN).
    """
    hk = np.mgrid[-3:4, -3:4].reshape(2, -1).T
    rr, cc = np.indices((256, 256), dtype=np.float32)
    Gs = lattices()[:n_frames]
    frames = np.empty((len(Gs), 256, 256), dtype=np.int16)
    for i, G in enumerate(Gs):
        o = ORIGIN + rng.normal(0, 0.5, 2)  # beam wander
        img = rng.normal(-3, 3.0, (256, 256)).astype(np.float32)
        img += rng.normal(0, 2.0, (256, 1)).astype(np.float32)  # banding
        for h, k in hk:
            direct = h == 0 and k == 0
            if not direct and rng.random() < 0.6:
                continue  # reflection not excited in this frame
            r, c = o + h * G[0] + k * G[1]
            if not (8 < r < 248 and 8 < c < 248):
                continue
            amp = 400 if direct else rng.uniform(40, 300) / (1 + 0.3 * (h * h + k * k))
            img += amp * np.exp(-((rr - r) ** 2 + (cc - c) ** 2) / (2 * 1.0**2))
        frames[i] = np.rint(img)
    return frames


def as_memmap(path, frames):
    """Write the frames to a raw file and return it memory-mapped, as process() needs it."""
    frames.tofile(path)
    return np.memmap(path, dtype=frames.dtype, mode="r", shape=frames.shape)
