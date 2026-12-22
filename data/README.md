# Data

Full scans are several gigabytes each and are not part of the repository. What is here are small samples, so that the
code can be run and tested without them.

| File | Content |
|---|---|
| `sample/measured_a.mrc`, `sample/measured_b.mrc` | **measured**: one block of 32 × 32 points from each of scans A and B, middle 152 × 152 px of the detector, int16, 48 MB each |
| `sample/sample_scan.mrc` | **synthetic**: 24 × 24 points, 128 × 128 px detector, int16, 19 MB |
| `sample/sample_truth.npz` | the true maps of the synthetic scan |
| `crop_scan.py` | cuts a sample out of a measured scan |
| `make_sample.py` | generates the synthetic scan |

## Measured samples

Real diffraction patterns with their counts unchanged. Each block crosses a boundary between two grains. The median
pattern has 10 (A) and 8 (B) spots in the fit. The header keeps only the calibration: voltage,
detector pixel, camera length, scan step and scan rotation. Everything else was left out, and the place of the block in the
scan is not given. The measured data are not under the MIT License; ask the author before you reuse them.

Strain is relative to the median lattice of the block, so its zero differs from the maps of the whole scan.

To cut a sample out of your own scan:

```bash
.venv/bin/python data/crop_scan.py data/my_scan.mrc data/my_sample.mrc --row 0 --col 0 --scan 32 --detector 152
```

## Synthetic scan

Every pattern is computed; nothing in it was measured. The calibration in the file
header is made up as well. The scan has three grains, rotated by about −3°, 0° and +3.5°, under a smooth strain
field spanning about 1 %. About 40 % of the reflections are missing in each pattern, and there is noise, row banding and a
slightly moving beam. Overlapping grains and detector distortion are not modelled.

`sample_truth.npz` holds `e11_pct`, `e22_pct`, `e12_pct`, `rot_deg`, `grains`, and the lattice (`G`, `G_ref`) and beam
position (`origin`) of every point. The true strain and rotation follow the definitions of `strain4d.measure()`, relative to the scan median, so they
compare directly with its maps. One scan point comes out with a random error of about 0.15 % in strain and
0.06° in rotation (`tests/test_sample.py`).

To regenerate it, or to make a larger one:

```bash
.venv/bin/python data/make_sample.py
.venv/bin/python data/make_sample.py --scan 64 --detector 256 --output data/big_scan.mrc   # 540 MB
```

The random seed is fixed, so the first command gives back the same files. The second also writes the true maps to
`data/big_truth.npz`.

## Your own scans

Put them in this folder. Git ignores everything in it except the files above.

- **Format:** `.mrc` from an FEI / Thermo Fisher microscope, one diffraction pattern per frame,
  shape (scan points, rows, columns). Files are memory-mapped, never loaded whole.
  `strain4d.analyze()` also takes `.npy` files, numpy arrays and `.mrc` files without the FEI header; then pass `dq_nm` and
  `scan_step_nm` yourself. Convert other formats (.emd, .dm4, .mib) to a numpy array first.
- **Calibration** is read from the FEI1 or FEI2 extended header: voltage and reciprocal pixel size, with FEI2
  also the scan step, scan rotation and camera length.
- **Scan:** square (N × N points). For another shape use `strain4d.analyze(..., scan_shape=(rows, cols))`.
