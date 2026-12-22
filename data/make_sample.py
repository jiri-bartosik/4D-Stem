"""Synthetic 4D-STEM scan with a known answer: strain, rotation and grains to compare the maps with.

Writes an int16 .mrc with an FEI2 extended header, read by strain4d.load4dmrc like a scan from the
microscope, and an .npz with the true strain, rotation and grains.

    .venv/bin/python data/make_sample.py                                      # data/sample/, 24 x 24 scan
    .venv/bin/python data/make_sample.py --scan 64 --detector 256 --output /tmp/big_scan.mrc

The film has three grains with different in-plane rotation and a smooth strain field across all of them.
Every frame has 25 possible reflections (orders -2 to 2), of which a random part is missing, on top of
diffuse scattering, noise, row banding and a slowly moving beam. Brightness and noise resemble a measured scan.
Not modelled: overlapping grains, dynamical contrast inside the disks, elliptical distortion.

Every frame has its own random stream, so the result does not depend on the block size.
"""

import argparse
import struct
from pathlib import Path

import numpy as np
from mrcfile.dtypes import HEADER_DTYPE

DEFAULT_OUTPUT = Path(__file__).resolve().parent / "sample" / "sample_scan.mrc"
SEED = 20240

# geometry; lengths in pixels are for a 128 px detector and scale with its size
G_PX_128 = 21.0  # |g1| = |g2|
G1_ANGLE_DEG = 20.0  # from the row axis towards negative columns: orders +-2 then fit even at the corners
DQ_NM_128 = 0.26  # reciprocal pixel size, nm^-1
VOLTAGE_V = 200e3
CAMERA_LENGTH_M = 0.2
SCAN_STEP_NM = 10.0
SCAN_ROTATION_DEG = 0.0
GRAIN_ROTATION_DEG = (-3.0, 0.0, 3.5)

SPOT_SIGMA = 1.1  # px
SPOT_JITTER = 0.1  # px; uneven filling of the small disks shifts every spot a little
P_MISSING = 0.4
NOISE = 1.5  # counts
FEI2_RECORD = 888  # bytes per frame
LABEL = b"SYNTHETIC 4D-STEM sample from data/make_sample.py, not a measurement"


def reference_lattice_true(detector=128):
    """Rows g1, g2 (row, col) of the scan-median lattice: square, g2 counter-clockwise from g1."""
    t = np.radians(G1_ANGLE_DEG)
    return G_PX_128 * detector / 128 * np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])


def ground_truth(scan=24, detector=128, seed=SEED):
    """True maps of the scan: strain and rotation as defined by detect.measure(), lattices, grains, beam position.

    Every strain component and the rotation have zero median over the scan. The median lattice that
    measure() takes as its reference is therefore G_ref itself, and its maps compare directly with these.
    """
    y, x = (np.indices((scan, scan)) + 0.5) / scan  # 0..1 across the scan, so any scan size shows the same film
    left = x + 0.25 * (y - 0.5) < 0.36
    top = y - 0.3 * (x - 0.7) < 0.5
    grains = np.where(left, 1, np.where(top, 2, 3))

    maps = {
        "e11_pct": 0.6 * np.sin(2 * np.pi * (0.7 * x + 0.2 * y)),
        "e22_pct": 0.9 * np.exp(-((x - 0.55) ** 2 + (y - 0.45) ** 2) / (2 * 0.22**2)),
        "e12_pct": 0.35 * np.cos(np.pi * y) * np.cos(np.pi * x),
        "rot_deg": np.array(GRAIN_ROTATION_DEG)[grains - 1] + 0.1 * np.sin(2 * np.pi * y),
    }
    maps = {key: m - np.median(m) for key, m in maps.items()}

    # real-space deformation F = R U; U is given in the crystal axes (e1 along g1, e2 = e1 turned by 90 degrees)
    G_ref = reference_lattice_true(detector)
    e1 = G_ref[0] / np.linalg.norm(G_ref[0])
    Q = np.array([e1, [-e1[1], e1[0]]])
    e11, e22, e12 = (maps[key] / 100 for key in ("e11_pct", "e22_pct", "e12_pct"))
    U = Q.T @ np.stack([np.stack([1 + e11, e12], -1), np.stack([e12, 1 + e22], -1)], -2) @ Q
    t = np.radians(maps["rot_deg"])
    R = np.stack([np.stack([np.cos(t), -np.sin(t)], -1), np.stack([np.sin(t), np.cos(t)], -1)], -2)

    rng = np.random.default_rng([seed, 0])
    wander = np.stack([0.6 * np.sin(2 * np.pi * (y + 0.1 * x)), 0.5 * np.cos(2 * np.pi * (0.8 * y - 0.1 * x))], -1)
    origin = np.array([0.505, 0.495]) * detector + wander + rng.normal(0, 0.1, (scan, scan, 2))
    return {
        **maps,
        "grains": grains.astype(np.int8),
        "G": G_ref @ np.linalg.inv(R @ U),  # reciprocal vectors follow g = F^-T g_ref
        "G_ref": G_ref,
        "origin": origin,
    }


def render_frame(rng, origin, G, detector):
    """One diffraction pattern, int16 counts."""
    rows = np.arange(detector, dtype=np.float64)
    width = 0.14 * detector
    diffuse = np.exp(-((rows - origin[0]) ** 2) / (2 * width**2))[:, None] * np.exp(
        -((rows - origin[1]) ** 2) / (2 * width**2)
    )
    img = 6.0 * diffuse

    for h in range(-2, 3):
        for k in range(-2, 3):
            if h == k == 0:
                height = 180 * np.exp(rng.normal(0, 0.4))
            else:
                # drawn before the test so that the stream does not depend on which spots are missing
                missing, strength = rng.random() < P_MISSING, rng.normal(0, 0.9)
                if missing:
                    continue  # reflection not excited in this frame
                height = 60 * np.exp(strength - 0.15 * (h * h + k * k))
            height = min(height, 1000.0)
            r, c = origin + h * G[0] + k * G[1] + rng.normal(0, SPOT_JITTER, 2)
            r0, c0 = max(0, int(r) - 10), max(0, int(c) - 10)
            box = (slice(r0, int(r) + 12), slice(c0, int(c) + 12))
            r2_r, r2_c = (rows[box[0]] - r) ** 2, (rows[box[1]] - c) ** 2
            for part, sigma in ((0.92, SPOT_SIGMA), (0.08, 3.0)):  # core and a weak halo
                img[box] += height * part * np.outer(np.exp(-r2_r / (2 * sigma**2)), np.exp(-r2_c / (2 * sigma**2)))

    img += np.sqrt(NOISE**2 + 0.5 * img) * rng.standard_normal(img.shape)
    # readout offset of the frame and of each row: a slow wave plus independent rows
    wave = 0.9 * np.sin(2 * np.pi * (rows / detector * 1.5 + rng.random()))
    img += rng.normal(-3, 2) + (wave + rng.normal(0, 0.3, detector))[:, None]
    return np.clip(np.rint(img), -32768, 32767).astype("<i2")


def mrc_header(n_frames, scan, detector, *, pixel, voltage=VOLTAGE_V, camera_length=CAMERA_LENGTH_M,
               step_nm=SCAN_STEP_NM, rotation_deg=SCAN_ROTATION_DEG, label=b""):
    """Main MRC header and the FEI2 extended header (one record per frame) as bytes.

    pixel is the size of a detector pixel in 1/m. Only the fields that load4dmrc.calibration() reads are
    filled in the FEI2 records.
    """
    head = np.zeros((), dtype=HEADER_DTYPE.newbyteorder("<"))
    head["nx"] = head["ny"] = head["mx"] = head["my"] = detector
    head["nz"] = head["mz"] = n_frames
    head["mode"] = 1  # int16
    for axis in "xy":
        head["cella"][axis] = detector * pixel * 1e10  # as the microscope software writes it
    head["mapc"], head["mapr"], head["maps"] = 1, 2, 3
    head["dmin"], head["dmax"], head["dmean"], head["rms"] = 0, -1, -2, -1  # MRC2014 for "not computed"
    head["nsymbt"] = n_frames * FEI2_RECORD
    head["exttyp"] = b"FEI2"
    head["nversion"] = 20140
    head["map"] = b"MAP "
    head["machst"] = (0x44, 0x44, 0, 0)  # little-endian
    head["nlabl"] = 1
    head["label"][0] = label

    record = bytearray(FEI2_RECORD)
    struct.pack_into("<ii", record, 0, FEI2_RECORD, 2)  # record size and version
    struct.pack_into("<d", record, 84, voltage)
    struct.pack_into("<dd", record, 156, pixel, pixel)
    struct.pack_into("<d", record, 301, camera_length)
    struct.pack_into("<4i", record, 587, 0, 0, scan, scan)  # scanned area: left, top, right, bottom
    struct.pack_into("<dd", record, 603, scan * step_nm * 1e-9, scan * step_nm * 1e-9)
    struct.pack_into("<d", record, 768, np.radians(rotation_deg))
    return head.tobytes(), bytes(record) * n_frames


def truth_path(output):
    """sample_scan.mrc -> sample_truth.npz"""
    output = Path(output)
    return output.with_name(output.stem.removesuffix("_scan") + "_truth.npz")


def make_sample(output=DEFAULT_OUTPUT, scan=24, detector=128, seed=SEED, block=256):
    """Write the scan and its ground truth; at most `block` frames are held in memory. Returns both paths."""
    output = Path(output)
    if output.suffix.lower() != ".mrc":
        raise ValueError(f"The output must be an .mrc file, not {output.name!r}.")
    if scan < 4 or detector < 96:
        raise ValueError("Need a scan of at least 4 x 4 points and a detector of at least 96 px.")
    output.parent.mkdir(parents=True, exist_ok=True)

    truth = ground_truth(scan, detector, seed)
    origin, G = truth["origin"].reshape(-1, 2), truth["G"].reshape(-1, 2, 2)
    n = scan * scan
    with open(output, "wb") as f:
        for part in mrc_header(n, scan, detector, pixel=DQ_NM_128 * 128 / detector * 1e9, label=LABEL):
            f.write(part)
        for i0 in range(0, n, block):
            frames = [
                render_frame(np.random.default_rng([seed, 1, i]), origin[i], G[i], detector)
                for i in range(i0, min(i0 + block, n))
            ]
            f.write(np.stack(frames).tobytes())
    np.savez_compressed(truth_path(output), **truth)
    return output, truth_path(output)


def main():
    parser = argparse.ArgumentParser(description="Generate a synthetic 4D-STEM scan with known strain and rotation.")
    parser.add_argument("--scan", type=int, default=24, help="scan points per side (default 24)")
    parser.add_argument("--detector", type=int, default=128, help="detector pixels per side (default 128)")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="the .mrc file to write; an existing "
                        "file is replaced (default data/sample/sample_scan.mrc)")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    try:
        paths = make_sample(args.output, args.scan, args.detector, args.seed)
    except ValueError as error:
        parser.error(str(error))
    for path in paths:
        print(f"{path}: {path.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
