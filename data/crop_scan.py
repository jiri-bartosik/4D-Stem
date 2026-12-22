"""Cut a small sample out of a measured scan: a square block of scan points and the middle of the detector.

The new file holds the measured counts unchanged. Of the header it keeps only the calibration that
load4dmrc.calibration() reads; everything else (instrument, times, stage position, ...) is left out.

    .venv/bin/python data/crop_scan.py data/my_scan.mrc data/my_sample.mrc --row 0 --col 0 --scan 32 --detector 152
"""

import argparse
from pathlib import Path

import numpy as np

from make_sample import mrc_header
from strain4d.detect import reference_lattice
from strain4d.io import load4dmrc


def crop_scan(source, output, row, col, scan=32, detector=152):
    """Write scan points row..row+scan, col..col+scan, with the direct beam in the middle of the detector."""
    source, output = Path(source), Path(output)
    if output.exists() and output.resolve() == source.resolve():
        raise ValueError("The output must be another file than the source.")
    with load4dmrc(source) as data:
        rows, cols = data.scan_shape
        if not (0 <= row <= rows - scan and 0 <= col <= cols - scan):
            raise ValueError(f"The block does not fit into the scan of {rows} x {cols} points.")
        origin, _, _ = reference_lattice(data.mean(step=max(1, data.n_frames // 4096)))
        r0, c0 = (int(round(x)) - detector // 2 for x in origin)
        if min(r0, c0) < 0 or r0 + detector > data.shape[1] or c0 + detector > data.shape[2]:
            raise ValueError(f"{detector} px around the direct beam do not fit on the detector.")
        cal = data.calibration()
        header = mrc_header(
            scan * scan, scan, detector, pixel=cal["dq_nm"] * 1e9, voltage=cal["voltage_kV"] * 1e3,
            camera_length=(cal["camera_length_mm"] or 0) * 1e-3, step_nm=cal["scan_step_nm"] or 0,
            rotation_deg=cal["scan_rotation_deg"] or 0, label=b"Block cut out of a measured 4D-STEM scan",
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        with open(output, "wb") as f:
            for part in header:
                f.write(part)
            for r in range(row, row + scan):
                first = r * cols + col
                block = data.data[first : first + scan, r0 : r0 + detector, c0 : c0 + detector]
                f.write(np.asarray(block).astype("<i2", casting="safe").tobytes())
    return output


def main():
    parser = argparse.ArgumentParser(description="Cut a small sample out of a measured scan.")
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path, help="the .mrc file to write; an existing file is replaced")
    parser.add_argument("--row", type=int, default=0, help="first scan row")
    parser.add_argument("--col", type=int, default=0, help="first scan column")
    parser.add_argument("--scan", type=int, default=32, help="scan points per side (default 32)")
    parser.add_argument("--detector", type=int, default=152, help="detector pixels per side (default 152)")
    args = parser.parse_args()
    try:
        path = crop_scan(args.source, args.output, args.row, args.col, args.scan, args.detector)
    except ValueError as error:
        parser.error(str(error))
    print(f"{path}: {path.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
