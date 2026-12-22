# Strain and rotation maps from 4D-STEM

[![CI](https://github.com/jiri-bartosik/4D-Stem/actions/workflows/ci.yml/badge.svg)](https://github.com/jiri-bartosik/4D-Stem/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776AB)

**How is a crystal stretched and turned at each point of a sample?** A 4D-STEM scan records a whole diffraction pattern
at every scan point. This project finds the Bragg spots in each pattern, fits a lattice to them and turns 65,536
patterns (8.6 GB) into maps of strain, lattice rotation and grains, in about 14 s on a two-core laptop
(with the file already in the disk cache).

The project was made during my internship and part-time work at the
[Institute of Physics of Materials](https://www.ipm.cz) of the Czech Academy of Sciences.

<p align="center">
  <img src="assets/maps.png" alt="Lattice rotation and strain maps of a measured scan" width="98%">
</p>
<p align="center">
  <img src="assets/fit.png" alt="A single diffraction pattern, and the same pattern with detected spots and the fitted lattice" width="70%">
</p>
<p align="center"><sub>Top: a measured scan of 256 × 256 points, 2.84 µm wide; strain is relative to the median lattice of the scan and
smoothed by a 5 × 5 median. Bottom: one of its diffraction patterns and the lattice fitted to it.</sub></p>

## What it does

- **Spots and lattice.** Finds the Bragg spots that stand out from the noise, with subpixel precision, and fits
  `p = origin + h·g1 + k·g2` to whichever reflections happen to be bright in that pattern.
- **Maps.** Strain tensor (ε11, ε22, ε12; in %, positive = stretched) separated from lattice rotation, spacings `d1`
  and `d2`, virtual bright field and fit quality. Strain is relative to the median lattice of the scan, or to a region
  you choose.
- **Grains.** Splits the scan by orientation and gives a table of medians for each grain.
- **Uncertainty.** A standard error for every scan point, and flags for outliers.
- **Export** to 32-bit TIFF and CSV.
- **Large files.** Scans are memory-mapped and read in blocks, never loaded whole.

## Results

Two measured scans, 256 × 256 points each, called A and B. Details and conditions: [`docs/validation.md`](docs/validation.md).

| | Scan A | Scan B |
| --- | --- | --- |
| Patterns with a fitted lattice | 99.98% | 98.30% |
| Points passing the quality check | 99.19% | 95.37% |
| Spots used in the fit, median (with the direct beam) | 13 | 7 |

**How far the maps can be trusted.** The spots of each pattern were split at random into two halves and the lattice was
fitted to each half separately. Correlation between the two resulting maps (1 = identical):

| | A, one point | A, 8 × 8 points | B, one point* | B, 8 × 8 points* |
| --- | --- | --- | --- | --- |
| Rotation | **0.99** | **1.00** | 0.86 | 1.00 |
| ε11 | 0.24 | **0.95** | 0.33 | 0.92 |
| ε22 | 0.40 | **0.97** | 0.43 | 0.96 |
| ε12 | 0.13 | **0.91** | 0.01 | 0.77 |

\* only the 24% of points with enough spots for both halves.

- **Rotation is reliable point by point** in scan A, and somewhat noisier in scan B. Grains are told apart by rotation
  only, so neighbours with a similar rotation are merged. The small grains of scan B are doubtful.
- **Read strain by regions, not by points.** At a single point the error is about as large as the signal; averages
  over 8 × 8 points (about 90 nm in scan A) are consistent.
- **Brightness leaks into strain.** Weak spots are found up to 0.14 px (A) and 0.16 px (B) too close to the centre. In
  scan B this makes the strain of bright and dim areas hard to compare, and raises its correlations above.

**What did not help:** subtracting a sloped background under each spot removed 30–57% of the shift of the weakest spots,
but the two halves did not agree better, and in scan A the error of a point grew. The simpler method stays.

## How it works

```mermaid
flowchart LR
    M[4D-STEM scan<br/>.mrc, memory-mapped] --> A[Mean pattern<br/>starting lattice]
    M --> D[Spot detection<br/>in blocks, parallel]
    A --> L[Lattice fit<br/>for every pattern]
    D --> L --> R[(results/*.npz)]
    R --> S[Strain, rotation,<br/>spacing maps]
    S --> G[Grains, uncertainty,<br/>TIFF and CSV]
```

1. **Clean:** subtract the median of each detector row, then smooth.
2. **Detect:** local maxima above a noise-based threshold, centred by an intensity-weighted mean.
3. **Fit:** weighted least squares, repeated until the choice of spots settles; poor fits are left out of the maps.
4. **Measure:** polar decomposition separates strain from rotation.

The full description, with sign conventions and data structures, is in [`docs/architecture.md`](docs/architecture.md).

## Quick start

Requires Python 3.12+. Small samples are included, so there is nothing to download: a block of 32 × 32 points from each
measured scan, and a synthetic scan with known strain.

```bash
git clone https://github.com/jiri-bartosik/4D-Stem && cd 4D-Stem
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt
jupyter lab notebooks/strain_maps.ipynb     # run all cells
```

| Notebook | Contents |
| --- | --- |
| [`strain_maps.ipynb`](notebooks/strain_maps.ipynb) | The whole procedure from a file to maps and a grain table. **Start here** |
| [`tutorial.ipynb`](notebooks/tutorial.ipynb) | Step by step on the synthetic scan, with the measured strain compared to the known one |
| [`scan_comparison.ipynb`](notebooks/scan_comparison.ipynb) | The two whole measured scans side by side; saved with its outputs, needs the full files to run |

**Your own scan:** put an `.mrc` file from an FEI / Thermo Fisher microscope into `data/` and change `filename` in
`strain_maps.ipynb`. The calibration and scan step are read from the header. See [`data/README.md`](data/README.md).

## Use as a library

```bash
pip install git+https://github.com/jiri-bartosik/4D-Stem
```

```python
import strain4d

scan = strain4d.analyze("data/sample/measured_a.mrc", n_jobs=1)

scan["e11_pct"], scan["rot_deg"], scan["valid"]   # maps; strain is NaN where the quality check failed
labels, grains = scan.grains()                    # grain number of every point, and a table with one row per grain
errors = scan.uncertainty()                       # standard error of every point, e.g. errors["se_e11_pct"]

grain1 = scan.measure(ref_mask=labels == 1)       # the same scan with strain relative to grain 1
strain4d.export_tiff("maps.tif", scan, ["e11_pct", "e22_pct", "rot_deg"], scan.scan_step_nm)
```

The example runs from a clone of the repository; elsewhere give the path of your own scan.

- **Input:** an `.mrc` or `.npy` file, or a numpy array of shape `(frames, rows, cols)` or
  `(scan rows, scan cols, rows, cols)`. For an array pass the calibration as `dq_nm` and `scan_step_nm`.
- **Scans that are not square:** pass `scan_shape=(rows, cols)`, or use a 4D array.
- **Repeated analysis:** `cache="lattices.npz"` keeps the fitted lattices. The next call loads them if the settings
  and the data are the same, judged by the file name, the time of its last change and 64 of its frames.
- **Several processes:** for large scans set `n_jobs` to the number of physical cores (the default is all logical
  ones, which was often slower on a two-core laptop). In a script, put the code under `if __name__ == "__main__":`,
  because the worker processes import it again.
- **Your own tables:** every map has the shape of the scan, so with pandas installed
  `pandas.DataFrame({name: scan[name].ravel() for name in scan})` works.
- **Single steps:** `load4dmrc`, `reference_lattice`, `process` and `measure` can be called one by one. All functions
  have docstrings; the sign conventions are in [`docs/architecture.md`](docs/architecture.md).
- **OpenCV:** the package installs `opencv-python-headless`. If you already have `opencv-python`, use a separate
  environment, because the two overwrite each other.

Two things to keep in mind when you interpret the numbers:

- **The error of a mean does not fall with √N.** Neighbouring points share part of their error, so do not divide by
  the square root of the number of points. One point has an error of 0.3–0.5% here, and averaging removes only part of
  it.
- **Strain axes are not map axes.** ε11 points along `scan.G_ref[0]` on the detector. How the detector is turned
  against the scan has to be calibrated before you speak of strain along a direction in the map.

## Tests

```bash
pytest -n 2 --dist loadfile                 # about 30 s
ruff check --no-fix .
```

108 tests check the lattice fit and strain algebra against exact values, the whole pipeline on synthetic patterns with
known strain, the measured samples, every kind of input, file headers and exports. They also check that the fast CPU code
gives the same numbers, bit for bit, as the plain frame-by-frame version. CI runs them all, plus the main notebook on a
measured sample.

## Limitations and next steps

- **Absolute spacings are not verified.** The header holds only a nominal calibration and the material is not
  confirmed. Relative strain does not depend on it.
- **Strain at one point has an error** of about 0.3% (A) and 0.5% (B), part of it systematic. That is comparable to
  the structure in the maps. A longer camera length or precession should help more than further processing.
- **One lattice per pattern.** Most points where two grains overlap fail the quality check; `strain4d.flag_outliers`
  marks many of the rest.
- **Rotation range.** Grains rotated by more than about 7–10° from the reference are not fitted correctly: most of
  their points are left out, but some get a wrong lattice that passes the quality check.

## Project structure

| Folder | Contents |
| --- | --- |
| `src/strain4d/` | The package: `scan.py` has `analyze()`, `io.py` opens scans, `detect.py` holds the single steps, `detect_batch.py` and `fit_batch.py` do the fast work, `analysis.py` has grains, uncertainty and exports |
| `notebooks/` | The three notebooks above |
| `data/` | Samples: a block of each measured scan and a synthetic scan, with the scripts that make them. Full scans go here too, ignored by git |
| `tests/` | Test suite |
| `docs/` | Architecture, validation and the scripts behind its figures |
| `results/` | Saved lattices, maps and tables, created when needed, ignored by git |

## Licence and data

The code and the synthetic sample are under the [MIT License](LICENSE). The whole measured scans are not included
because of their size (8.6 GB each). The licence does not cover the measured data: the two measured samples, the
figures made from the scans and the outputs saved in the notebooks. Ask the author before you reuse them.
