# Architecture

How the code in `src/strain4d/` is divided, how data flow through it, and the rules to keep when changing it. How accurate and
fast it is: [validation.md](validation.md).

## Purpose

A 4D-STEM scan holds a diffraction pattern for every scan point (in the scans used here 256 × 256 points with 256 ×
256 px patterns). In each pattern the code finds the Bragg spots and fits a lattice `p = o + h·g1 + k·g2` through
them. From `g1` and `g2` it computes maps over the scan: spot distances, interplanar spacings `d` and their relative
change, the strain tensor and the lattice rotation.

## Layout

| Path | Content |
|---|---|
| `src/strain4d/scan.py` | `analyze()`: all steps in one call, from a file or an array to a `StrainResult` |
| `src/strain4d/io.py` | Opens an MRC file as a memory map; calibration from the header, mean pattern |
| `src/strain4d/detect.py` | Public interface: spot detection, lattice fit, `process()`, `measure()`, saving and loading, plots |
| `src/strain4d/detect_batch.py` | Spot detection for a whole block of patterns (numpy or cupy); this is what `process()` runs |
| `src/strain4d/fit_batch.py` | Lattice fit for many patterns at once |
| `src/strain4d/analysis.py` | Everything computed from a finished result: grains, reflection maps, uncertainty, export, distortion |
| `tests/` | pytest suite on synthetic data with known strain |
| `notebooks/strain_maps.ipynb` | Main notebook: from a file to maps and the grain table |
| `notebooks/tutorial.ipynb` | Tutorial: the method step by step and work with the result |
| `notebooks/scan_comparison.ipynb` | Scans B and A side by side |
| `data/sample/sample_scan.mrc` | Small synthetic scan, made by `data/make_sample.py` |
| `data/sample/measured_a.mrc`, `measured_b.mrc` | Small blocks of scans A and B, cut out by `data/crop_scan.py` |
| `data/`, `results/` | Real scans (8.6 GB each) and saved results (`*_lattice.npz`, about 11 MB); not in git |
| `docs/validation_figures.py`, `docs/benchmark.py` | Produce the numbers, figures and times in `validation.md` |

Python 3.12 or newer; the dependencies are in `pyproject.toml` and installed with the package. cupy is optional and
needed only by `backend="gpu"` and `"auto"`. `requirements.txt` pins the versions the project is tested with.

## Data flow

```mermaid
flowchart TD
    F[".mrc file, int16"] -->|"load4dmrc: memory map, nothing is loaded"| D[data]
    D -->|"calibration()"| C["dq_nm, scan step"]
    D -->|"mean(step=16)"| M[mean pattern]
    M -->|"reference_lattice()"| L["starting lattice: origin, G"]
    D --> P["process(): blocks of patterns in worker processes"]
    L --> P
    P -->|"background, smoothing, threshold, maxima, centroid, lattice fit"| R["result: origin, G, n_peaks, resid, i0, spots"]
    R <-->|"save_result, load_matching_result"| S["results/*.npz"]
    R -->|"measure()"| X["maps: |g|, d, Δd/d, ε11, ε22, ε12, rotation, quality"]
    C --> X
    X --> A["plot_maps(), analysis.py: grains, uncertainty, export"]
    R --> A
```

`detect_batch` imports from `detect`, so `detect` imports `detect_batch` only inside the functions that need it; at
module level the imports would be circular. `fit_batch` depends on numpy alone. `analysis` uses `median_smooth` from
`detect`.

## Conventions and data structures

- **Coordinates** are always `(row, column)` in detector pixels. In plots x = column and y = row.
- **Lattice:** `origin`, shape `(2,)`, is the position of the direct beam. The rows of `G`, shape `(2, 2)`, are `g1`
  and `g2`. A spot with indices `(h, k)` lies at `origin + h·g1 + k·g2`.
- **Spots** of one pattern: array `(N, 3)` with columns `[row, column, height]`, brightest first. The fit relies on
  this order: of two spots at one node, the brighter wins.
- **Result of `process()`:** a dictionary with, for each pattern, `origin (n, 2)`, `G (n, 2, 2)`, `n_peaks`, `resid`
  and `i0`; then `indices`, `n_frames` and the provenance `source` (file name), `start_origin`, `start_G`, `params`
  (JSON), `bf_radius`, `fingerprint`, `backend` and `created`. A pattern without a fit has `n_peaks = 0` and NaN in `origin`, `G` and
  `resid`.
- **Stored spots** (`keep_peaks=True`, the default): `peaks (K, 3)` holds the spots of all patterns one after another,
  `peak_counts` their number in each pattern. These are all detected spots, not only those used in the fit.
- **Maps from `measure()`:** a dictionary of scan-shaped arrays; points that failed the quality check are NaN,
  except in `n_peaks`, `resid`, `bf` and the boolean `valid`.
- **Work unit:** the tuple `(filename, dtype, offset, shape, indices, origin, G, bf_radius, parameters)`. Workers get
  only the file path and indices, never data.

## Algorithm for one pattern

Defaults of `process()` (`detect.PROCESS_DEFAULTS`): `blur_sigma=1.0`, `min_distance=4`, `peak_threshold=5.0`,
`refine_radius=3`, `snr=6.0`, `tol=3.0`, `min_peaks=4`.

1. **Background:** subtract the median of each detector row, which removes the offset and horizontal banding. Missing
   pixels (NaN) are left out of the median and set to 0.
2. **Smoothing:** Gaussian filter with a kernel of `2·ceil(3σ) + 1` (7 × 7 for σ = 1).
3. **Threshold:** the noise is 1.4826 × MAD of every fourth pixel in each direction of the smoothed pattern; the
   threshold is the larger of `peak_threshold` and `snr × noise`.
4. **Local maxima:** pixels above the threshold that are the maximum of an elliptical neighbourhood of radius
   `min_distance`. A border of that width is left out. Touching maxima are merged into the strongest pixel.
5. **Prominence:** a spot must exceed the 30th percentile of its 15 × 15 px surroundings by half the threshold.
6. **Sub-pixel position:** centroid of a 7 × 7 px window after subtracting its 20th percentile.
7. **Lattice fit** (`fit_lattice`):
   - each spot gets the nearest node of the starting lattice; spots further than `tol` are dropped;
   - the first pass is more tolerant, `tol + 0.12·r` (at most 0.45 of the shorter vector), so that a grain rotated by
     up to about 7° is still indexed;
   - weighted least squares for `origin`, `g1` and `g2`, with squared residuals weighted by spot height; at most three
     passes, fewer if the selection of spots stops changing;
   - the fit fails (NaN) with fewer than `min_peaks` spots, all spots on one line, or a degenerate lattice;
   - `resid` is the RMS misfit in pixels with `2n − 6` degrees of freedom.
8. **Bright field:** `i0` is the sum of the background-subtracted pattern in a 9 × 9 px square around the reference
   centre.

## Measurement (`measure`)

- **Quality check:** a pattern is valid when `n_peaks ≥ 4` and `resid ≤ 0.6` px.
- **Reference:** `G_ref` has the median orientation and median stretch of the valid patterns, of the whole scan or of
  `ref_mask`. Medians of the separate components of `G` would not form a real lattice when grains differ in
  orientation.
- **Distances:** `|g1|` and `|g2|` in pixels, `d = 1 / (|g|·dq_nm)`, `Δd/d = |g_ref| / |g| − 1`.
- **Strain and rotation:** in real space `F = G⁻¹·G_ref`, split by polar decomposition into a rotation and a stretch,
  `F = R·U`.
  - Strain is `U − 1` in the crystal axes of the reference: axis 1 along `g1_ref`, axis 2 turned from it by 90°
    towards `g2`. It contains no contribution of the lattice rotation. Positive ε11 and ε22 mean a larger spacing than
    the reference (tension); ε12 is the tensor shear, half of the engineering shear.
  - Rotation is the angle of `R`, positive counter-clockwise in the displayed pattern (rows down, columns right). Its
    sign does not depend on which vector is called `g1`.
- **Order of the vectors:** `reference_lattice` returns a pair with `g2` counter-clockwise from `g1`. Of the four
  equivalent pairs it takes the one whose `g1` points closest to `g1_towards` (default: down and to the left). Two
  scans of one specimen then share the axes of ε11 and ε22 and the indices `(h, k)`. The choice switches at the
  detector axes, 45° from the vectors of the two real scans.
- **Axes of the maps:** each map stays in the axes of its scan. Scans with a different `scan_rotation_deg` are rotated
  against each other by the difference.

## Processing a scan (`process`)

1. Pattern indices are split into units of at most `chunk` (1024) patterns, with at least four units per process.
2. A `ProcessPoolExecutor` hands them out. Processes are started with `spawn`, because the thread pool of OpenCV does
   not survive `fork`. Each maps the file itself and reads 256 patterns at a time.
3. Results are joined in the order of the units, so they do not depend on the number of processes.

**`n_jobs`:** `None` = every logical CPU available, `1` = no worker processes, negative counts from the end (`-2` =
all but one). There are never more processes than CPUs or units. With `None`, jobs under 2048 patterns run in one
process.

| `backend` | What runs |
|---|---|
| `"cpu"` (default) | `detect_batch.process_block` with numpy and OpenCV in `n_jobs` processes |
| `"gpu"` | the same code with cupy, driven from the main process; `n_jobs` is ignored |
| `"auto"` | times one block (256 patterns) on both; takes the GPU only if it returns the same lattices and beats the CPU at ideal scaling |
| `"reference"` | `detect._process_block`, pattern by pattern; about 3× slower, for checking |

**Saved results.** `load_matching_result(path, data, origin, G, **params)` takes the detection parameters meant for
`process()` and returns the saved result only if it belongs to them; otherwise it prints the reason and returns `None`.
Compared are the source file name, a fingerprint of the data (shape, pixel type, time of the last change of the file, 64
frames), that all frames were processed, the starting lattice (to 0.001 px) and the parameters. `analyze(cache=...)`
uses the same check and refuses to replace an `.npz` file that is not one of these results.

## Modules in detail

**`io.py`.** `load4dmrc.data` is a `np.memmap` of shape `(patterns, rows, columns)`.

- `calibration()` reads the first record of the FEI1/FEI2 extended header: `voltage_kV` and `dq_nm` (nm⁻¹ per pixel).
  FEI2 adds `scan_step_nm`, `scan_rotation_deg` and `camera_length_mm`; what the header does not give is `None`.
- `mean(step, chunk)` averages in blocks; `step=16` reads only every 16th pattern.
- `scan_shape` assumes a square scan.

**`detect_batch.py`.** The same steps as `subtract_background` and `_find_peaks`, written for a block of patterns and
an array namespace `xp` (numpy or cupy).

- The *dense part* (row medians, smoothing, thresholds, local maxima) exists twice with the same numbers.
  `_dense_frames` goes pattern by pattern so that each stays in the processor cache, and smooths with OpenCV. `_dense`
  with `_local_maxima` is pure array code for cupy.
- The *sparse part* (`_candidates`, `_assemble`) tests prominence and computes centroids for all candidates at once.
  Rare cases, such as spots at the detector edge, are finished on the CPU.

**`fit_batch.py`.** `fit_lattice_flat` (one list of spots with pattern numbers) and `fit_lattice_batch` (padded array)
do exactly what `fit_lattice` does, for all patterns of a block.

**`analysis.py`.** Works only with the result of `process()` and the maps of `measure()`; it never reads the scan.

- *Grains:* `segment_grains` splits scan points at the valleys of the rotation histogram and calls each connected
  region of one orientation a grain. It suits grains with distinct orientations; a continuously bent crystal would be
  cut arbitrarily. `grain_table` gives medians for each grain.
- *Reflection maps:* `index_peaks` assigns `(h, k)` to the stored spots; `reflection_maps` turns them into a map of
  the height of a chosen reflection, a virtual dark field limited to detected spots.
- *Uncertainty:* `uncertainty_maps` gives the standard error of every point from the covariance of its fit, with the
  typical misfit of a spot taken from the whole scan as a function of brightness. `neighbour_noise` measures only the
  random part; `flag_outliers` marks points that stand out from their surroundings.
- *Export:* `export_tiff` writes a 32-bit TIFF with named layers, `export_csv` a table.
- *Distortion:* `distortion_switch(result, remove_distortion)` returns the lattices to use and a note. Off, that is
  the result itself and `None`. On, it is a corrected copy and a line that `plot_maps` and `mark_figure` print above
  figures; exports get the suffix `_undistorted` and carry the note inside. The correction assumes a square lattice,
  so it is off by default. Saved results always stay uncorrected, and functions that use the stored spots need the
  uncorrected result.

## Rules for changes

- **Never load a whole scan.** Use only memory maps and blocks of at most 1024 patterns, and tune on a sparse subset
  (every 8th row and column = 1024 patterns). A full run peaks at about 1 GB per process, mapped pages included.
- **The algorithm exists more than once.** The reference is in `detect.py`; `detect_batch.py` (dense part twice) and
  `fit_batch.py` are the fast versions. Change all of them. The tests check that they agree bit for bit.
- **Run `pytest` after every change.**
- **Load saved results through `load_matching_result`**, so that a change of parameters is noticed. It cannot notice a
  change of the algorithm; then recompute.

## Known limits

- **`_blur_xp` equals OpenCV bit for bit** when the detector width is divisible by 8 (checked for 256) and the
  processor has fused multiply-add. Otherwise spot positions differ by about 1e-5 px at most.
- **One lattice per pattern.** Points where two grains overlap are meant to be rejected by the quality check.
- **Grains rotated by more than about 7–10°** from the reference are not fitted correctly: most of their points are left
  out, but some get a wrong lattice that passes the quality check. A square lattice turned by 36.9° shares part of its
  nodes with the unrotated one, and such a grain can look unrotated and unstrained.
- **The first-order spots must lie at least about 7 px from the direct beam.** Closer ones merge with it, and the
  starting lattice is then built from more distant spots. Give `start=(origin, G)` in that case.
- **A square scan and an FEI header** are assumed by `scan_shape` and `calibration()`.
- **Strain at single points is uncertain**, partly because weak spots are displaced towards the direct beam.
  Subtracting a background plane removes only part of that, and the default centroid was kept. Accuracy, calibration
  and distortion are covered in [validation.md](validation.md).
