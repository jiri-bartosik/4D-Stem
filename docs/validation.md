# Validation

How far the maps can be trusted, how fast they are made, and what has not been checked. Measured on two real scans,
called A and B. Each has 256 × 256 scan points with a 256 × 256 px pattern in every one
(65,536 patterns, 8.65 GB). Their bright-field images show different places. The repository
holds only a small block of each (`data/sample/measured_a.mrc`, `measured_b.mrc`); the numbers below come from the whole
scans.

Unless noted otherwise, `python docs/validation_figures.py` prints the numbers of sections 2 to 5 and draws the
figures from the saved results; `python docs/benchmark.py` measures the times. Values in the tables marked † come from
separate one-off analyses that have no script here.

## 1. Summary

- **Rotation maps can be read point by point.** Two independent halves of the reflections agree with a correlation of
  0.99 (A) and 0.86 (B). The error of one point is about 0.1–0.2°.
- **Strain maps cannot.** At single points the halves correlate only 0.01–0.43. Averaged over 8 × 8 points (89 nm in
  scan A), they reach 0.91–0.97 in scan A and 0.77–0.96 in scan B. Read strain by regions or grains.
- **Weak spots are displaced.** Weak first-order spots sit up to 0.14 px (A) and 0.16 px (B) closer to the
  direct beam than their lattice node, so part of the contrast in the strain maps belongs to spot brightness.
  Subtracting a sloping background removes only part of it, at a cost, and is not used. In scan B this bias also
  inflates the correlations above, so compare its bright and weak regions with caution.
- **Absolute `d` is not verified.** The calibration in the file header is nominal, and the material is unknown.
  Relative strain does not depend on it.
- **Distortion correction hardly matters for relative strain:** it changes strain by at most 0.08 %.
- **Results are repeatable** bit for bit, whatever the number of processes.
- **A scan takes about 14 s** on a two-core laptop with two processes.

## 2. Fit quality

A point is *valid* when its lattice was fitted through at least 4 spots with a misfit of at most 0.6 px.

| | A | B |
|---|---|---|
| Patterns with a fitted lattice | 99.98 % | 98.30 % |
| Valid points | 99.19 % | 95.37 % |
| Spots per pattern, median | 13 | 7 |
| Misfit, median | 0.311 px | 0.313 px |
| Patterns with only 4 or 5 spots | 0.0 % | 27.5 % |
| `d1`, `d2`, median (nominal scale) | 1.7980, 1.7910 Å | 1.7993, 1.7902 Å |
| Outliers: over 6σ from their 5 × 5 surroundings, share of valid points | 1.40 % | 1.15 % |
| Valid points with \|Δd\| over 3 % | 1 | 1660 (2.7 %) |
| Range of Δd1 over valid points | −12.9 to +2.2 % | −5.3 to +6.7 % |
| Range of Δd2 over valid points | −2.4 to +2.4 % | −19.2 to +8.7 % |

![Spots per pattern and misfit of the lattice fit for both scans](img/validation/fit_quality.png)

*Fig. 1. Spots used in the fit and its misfit. Vertical lines are the limits of the quality check.*

With 4 or 5 spots (direct beam included), a fit of six parameters has only two to four degrees of freedom, so in scan B
the misfit says little about the quality of many points.

**The quality check does not look at the result itself.** One point of scan A (row 32, column 233) passes with Δd1 =
−12.9 %. In scan B, 11 valid points exceed 5 %; the other large values are between 3 and 5 %, and the data cannot tell
which of them are real. `analysis.flag_outliers` marks points that stand out from their surroundings; it catches both
−12.9 % and −19.2 %.

![Invalid points and outliers over the virtual bright field](img/validation/valid_points.png)

*Fig. 2. Invalid points (orange) and outliers (blue) over the virtual bright field. Percentages are shares of all
points.*

In scan A, invalid points follow grain boundaries and fill a few small grains. In scan B they also form clusters inside
regions.

**Sensitivity to settings.†** Changing `tol` (2–5), `min_peaks` or `max_resid` (0.4–1.0) does not change the fitted
lattices, only which points are valid (44–98 % in scan B). That selection matters: raising `min_peaks` from 4 to 8 moves
the median `d1` of scan B by 0.5 %. Taking a region instead of the whole scan as the reference moves the maps by up to
0.4 % (A) and 1.3 % (B), depending on the region.

## 3. Strain and rotation

### Two independent halves of the reflections

The spots of every pattern were split at random into two halves and the lattice fitted through each. If spot positions
carried only real strain, both maps would be the same. The table gives the correlation between them:

| Quantity | A, point | A, 8 × 8 block | B, point | B, 8 × 8 block |
|---|---|---|---|---|
| ε11 | 0.24 | 0.95 | 0.33 | 0.92 |
| ε22 | 0.40 | 0.97 | 0.43 | 0.96 |
| ε12 | 0.13 | 0.91 | 0.01 | 0.77 |
| Rotation | 0.99 | 1.00 | 0.86 | 1.00 |

![Maps of ε11 and rotation from two halves of the reflections](img/validation/split_halves.png)

*Fig. 3. ε11 and lattice rotation from two halves of the reflections. Grey: at least one half has fewer than four
spots.*

- Three different random splits gave values within about 0.01 of each other.
- Both halves need four spots, which holds for 83 % of the points in scan A but only 24 % in scan B (196 of 1024 blocks).
  The columns for scan B therefore describe mainly the regions with many spots.
- The test finds only errors that differ between the halves. A displacement shared by all spots of a pattern stays
  hidden. The displacement of weak spots below is partly shared and raises the correlations, most of all in scan B.

### Error of one scan point

| Quantity | Scan | From the halves | From the fit | Neighbours | Simulation† | Spread of the map |
|---|---|---|---|---|---|---|
| ε11, % | A | 0.35 | 0.29 | 0.14 | 0.20 | 0.53 |
| ε22, % | A | 0.30 | 0.28 | 0.14 | – | 0.56 |
| ε12, % | A | 0.22 | 0.20 | 0.09 | 0.14 | 0.29 |
| Rotation, ° | A | 0.13 | 0.12 | 0.05 | 0.08 | 2.03 |
| ε11, % | B | 0.56 | 0.54 | 0.42 | 0.40 | 1.30 |
| ε22, % | B | 0.54 | 0.51 | 0.39 | – | 1.25 |
| ε12, % | B | 0.36 | 0.38 | 0.25 | 0.30 | 0.54 |
| Rotation, ° | B | 0.20 | 0.22 | 0.14 | 0.16 | 0.87 |

- *From the halves*: half of the robust spread of their difference.
- *From the fit*: median of `uncertainty_maps`, from the covariance of each fit.
- *Neighbours*: scatter between neighbouring points. It underestimates the error, because neighbours share much of it.
- *Spread of the map*: standard deviation over valid points.

### Displacement of weak spots

For every stored spot, its distance from the lattice node was measured along the direction from the direct beam and
averaged by brightness over hundreds of thousands of spots.

![Radial displacement of spots against their brightness](img/validation/spot_displacement.png)

*Fig. 4. Mean displacement of spots from their lattice node, in tenths of the spots by brightness. Negative means
closer to the direct beam. The standard error of every mean is below 0.004 px if spots count as independent;
resampling whole regions of the scan gives about 0.02 px for the weakest tenth.*

| First-order spots | A | B |
|---|---|---|
| Weakest tenth | −0.14 px | −0.12 px |
| Largest displacement | −0.14 px (weakest tenth) | −0.16 px (fourth tenth) |
| Brightest tenth | +0.02 px | +0.05 px |
| Length of the lattice vector | 32.3 px | 25.6 px |

Relative to the vector this is 0.4–0.6 %, similar to the whole spread of ε11 in scan A. The (±1, ±1) spots behave the
same way in scan B; in scan A their dependence is not clear.

Bright spots dominate the fit, because the weight of a spot grows with its height. A pattern whose first-order spots
are weak therefore gets a slightly smaller lattice and a larger `d` than a pattern of the same crystal with strong
ones. Strain maps thus take over some of the contrast of spot brightness, that is, of local tilt and thickness.

One contribution is background that falls away from the direct beam under a weak spot and pulls its centroid inwards.
It explains only part of the displacement, as the following test shows.

### Test: subtracting a sloping background

The centroid of every stored spot was recomputed with other background estimates, on all 65,536 patterns of both
scans. The baseline reproduced the stored centres. Compared were a constant background, a plane fitted to the border
of the 7 × 7 px window, a plane from a ring 5–6 px from the spot, and the second plane with a 5 × 5 px window. The
scripts of this experiment are not included. Uncertainties are from a block bootstrap; ranges span the three plane
variants.

| | A, now | A, plane | B, now | B, plane |
|---|---|---|---|---|
| Displacement, weakest tenth, first order | −0.142 px | −0.063 to −0.099 (±0.024) | −0.119 px | −0.051 to −0.055 (±0.014) |
| Correlation of the halves, ε11, point | 0.237 | 0.198–0.224 | 0.331 | 0.220–0.296 |
| Correlation of the halves, ε22, point | 0.394 | 0.319–0.362 | 0.436 | 0.300–0.385 |
| Error of one point from the halves, ε11 | 0.34 % | 0.36–0.39 % | 0.56 % | 0.50–0.53 % |
| Brightness leakage, % strain per e-fold | −0.028 (±0.006) | −0.002 to −0.013 (±0.006) | −0.248 (±0.016) | −0.145 to −0.191 (±0.017) |
| Pull towards whole pixels | below 1 % | 3–19 % | at most 2.3 % | 7–28 % |

*Brightness leakage* is the slope of the strain difference between the halves, (ε11 + ε22)/2, against the difference
in the logarithm of their first-order spot heights. Real strain cancels in it.

- **A plane removes 30–57 % of the displacement**, not all of it. A constant background changes almost nothing.
- **It has a cost.** Planes pull centres towards whole pixels, and on synthetic bright spots the centres scatter by
  0.05–0.12 px instead of 0.01 px.
- **The outcome differs between the scans.** In scan A the error of one point grows; in scan B it falls a little, and so
  does the misfit. The correlations fall in both, but in scan B that is not simply a loss, as the next point shows. The
  default centroid was kept.
- **Brightness inflates the correlations of scan B.** Both halves share its bias. Regressing spot brightness (the heights of the
  first-order spots) out of both halves removes about 60 % of the covariance they share in ε11 and lowers its correlation from 0.33 to 0.16 (point)
  and from 0.94 to 0.84 (8 × 8 block). In scan A it removes 37 %, and the correlation falls from 0.24 to 0.16 (point)
  and from 0.95 to 0.93 (block). The regression may also remove real strain that follows brightness, so these are not
  corrected values.
- **Treat strain differences between bright and weak regions of scan B with caution.**
- The cause of the remaining displacement is not established. Fitting a Gaussian together with a plane is untested.

**Diffuse background in the synthetic sample.** Subtracting row medians leaves the slope of a diffuse background
around the direct beam. In `data/sample` this raises absolute strain by about 0.02 % (ε11) and 0.07 % (ε22). It
largely cancels in strain relative to the scan median. It has not been measured on the real scans.†

### What else is known about the spot positions†

These analyses judged the misfit of the fit, not the displacement above.

| Question | Finding |
|---|---|
| How much of the misfit is random? | 0.15 px (A) and 0.18 px (B) of 0.29 px; the rest repeats at neighbouring scan points |
| Is it fixed to the detector position? | Mostly not: this explains 11–14 % (A) and 13–16 % (B) of it |
| Is it local and particular to each reflection? | Yes: the mean of one reflection over 8 × 8 points explains 48 % (A) and 39 % (B) |
| Do opposite reflections move together? | No: correlation −0.11 to +0.06, so pairing them does not help |
| Does the shape of the spot predict it? | No: at most 1 % explained |
| Does another way of finding the centre lower the misfit? | Not in 4,096 patterns of scan A: 0.28–0.33 px against 0.27 px now (windows of 3, 5 and 7 px, plane subtraction, trimmed weights, parabola). For both scans see the test above |
| Do other fit weights help? | Little: disagreement of the halves 0.72 → 0.62 % in scan A, unchanged in scan B |

A likely explanation, consistent with these findings but not proven: the disk is not resolved. The nominal convergence angle
(not in the file header) gives a disk radius of 1.1–1.4 px, while spots on the detector have about 2 px, so an uneven distribution of intensity
inside the disk shifts the whole spot without a measurable change of shape.

## 4. Distortion correction

`analysis.estimate_distortion` finds the stretch of the pattern that would make the measured lattices square: ±0.37 %
along 20° from the detector row axis in scan A and ±0.49 % along 23° in scan B. The switch `remove_distortion` removes it;
it is off by default.

| Quantity | A, off → on | B, off → on |
|---|---|---|
| `d1`, median | 1.7980 → 1.7942 Å | 1.7993 → 1.7939 Å |
| `d2`, median | 1.7910 → 1.7949 Å | 1.7902 → 1.7958 Å |
| Angle `g1`–`g2`, median | 89.66° → 90.00° | 89.58° → 90.01° |
| ε11, change at a point | 0.022 % RMS, at most 0.046 % | 0.012 % RMS, at most 0.053 % |
| ε22, change at a point | 0.021 % RMS, at most 0.051 % | 0.012 % RMS, at most 0.051 % |
| ε12, change at a point | 0.015 % RMS, at most 0.042 % | 0.011 % RMS, at most 0.080 % |
| Rotation, change at a point | 0.001° RMS, at most 0.028° | 0.004° RMS, at most 0.065° |

![ε11 without and with the correction and their difference](img/validation/distortion_correction.png)

*Fig. 5. ε11 without the correction, with it, and the difference on the same colour scale.*

The same stretch is in every pattern and in the reference, so it cancels to first order in relative strain. The rest
is proportional to the rotation of a grain against the reference and is more than ten times smaller (RMS) than the
error of one point.

**The correction is right only if the lattice is square in projection** (a cubic crystal along [001]), which is not
confirmed. It would also erase a real tetragonal distortion. That both scans show the same direction does not prove
that the instrument causes it: the crystal has the same orientation on the detector in both (`g1` at −43° and −41°
from the row axis towards the column axis).

## 5. Calibration

| From the file header | A | B |
|---|---|---|
| Accelerating voltage | 200 kV | 200 kV |
| Detector pixel | 0.17239 nm⁻¹ | 0.21749 nm⁻¹ |
| Camera length | 258 mm | 204 mm |
| Scan step | 11.109 nm | 15.820 nm |
| Scan rotation | 0° | 90° |
| Pixel × camera length | 44.477 | 44.369 |

**The pixel size is nominal, not measured.** Pixel × camera length is nearly the same constant in both scans (0.24 %
apart), so the agreement of `d` between them does not confirm the scale.

**Two SAED images give a different spacing.** Both have a burnt-in 5 nm⁻¹ scale bar. The images are not
included, because their origin is not known.

| | SAED image 1 | SAED image 2 |
|---|---|---|
| Scale bar, 5 nm⁻¹ | 63 ± 1 px | 100 ± 1 px |
| Nearest strong spots | 4 spots, 59.7 px | 4 spots, 83.0 px |
| Their `d` | 2.11 Å (2.08–2.15) | 2.41 Å (2.39–2.44) |
| Next group | 4 spots, distance ratio 1.414 | 2 spots, 2.12 Å, distance ratio 1.139 |

- The first image is a square lattice. The second fits the [110] axis of a face-centred cubic lattice, where the ratio
  of the 200 and 111 distances should be 1.155. Both contain a reflection near 2.11 Å.
- Both also have weak spots at about half-way positions, so the real cell is larger or less symmetric than simple
  face-centred cubic.
- The scans have their first order at 5.56–5.59 nm⁻¹, `d` = 1.79–1.80 Å. No strong SAED reflection matches.
- If the images come from the same specimen and show the same square lattice, the scale of the scans is off by about
  18 % (15–20 % depending on how the scale bar is read). Whether they do is not known.

Until this is settled, treat `d` in ångströms in tables and exports as indicative only.

## 6. Performance

Intel i3-8145U (2 cores, 4 threads), 19.9 GB of memory, 1 December 2026, with a browser, an editor and other programs
running. The clock moved between 2.4 and 3.7 GHz under load.

![Time of a full run and the share of each step](img/validation/timing.png)

*Fig. 6. Left: full run of scan A; each point is one run. Right: share of each step in the time of one core (4096
patterns, 1.67 s).*

Full run of scan A, file in the page cache, the other scan evicted from it:

| Processes | Earlier the same day | Fastest, evening | All evening runs, s |
|---|---|---|---|
| 1 | 24.5 s | 26.0 s | 26.0, 27.3, 28.7, 35.9 |
| 2 | 14.2 s | **14.2 s** | 14.2, 14.5, 14.9, 37.3 |
| 3 | – | 15.8 s | 15.8, 18.6, 20.6 |
| 4 | 13.4 s | 16.4 s | 16.4, 19.1, 19.5, 25.6, 35.6 |

- **Two processes are the best choice on this machine.** Four gained 6 % earlier in the day, but in the evening every
  run with four was slower than three of the four runs with two. Two threads share the cache of one core. The default,
  `n_jobs=None`, counts threads, not cores, so set `n_jobs=2` here. Other machines may differ.
- The three runs of 36–37 s came right after one another. What slowed them was not found.
- **One core** needs 408 µs per pattern. The lattice fit takes 2 % of it. A compiled kernel (numba or C) for the row
  medians and the loop around them is the remaining way to speed it up without changing the results.
- **From disk:** reading the file takes 8.9 s (968 MB/s), from the page cache 1.4–1.9 s. A full run with four
  processes and the file not in the cache took 22.2 s.
- **Memory:** 0.9–1.2 GB per process at the peak, most of it mapped pages of the file.

**Two scans in a row do not fit in memory.** Together they have 17.3 GB, and about 15 GB was left for the page cache.
Parts of the files are then read again and the system starts swapping:

| In the page cache | 1 process | 2 processes | 4 processes | One core |
|---|---|---|---|---|
| Both files | 29.6 s | 29.8 s | 26.8 s | 799 µs per pattern |
| Only the processed file | 26.0 s | 14.2 s | 16.4 s | 408 µs per pattern |

Steps that work on a saved result:

| Step | A | B |
|---|---|---|
| `load_result` | 114 ms | 43 ms |
| `measure` | 733 ms | 619 ms |
| `uncertainty_maps` | 691 ms | 348 ms |
| `flag_outliers` (4 maps) | 319 ms | 233 ms |
| `reflection_maps` (4 reflections) | 190 ms | 90 ms |
| `segment_grains` | 74 ms | 37 ms |
| `estimate_distortion` | 58 ms | 27 ms |
| `grain_table` | 28 ms | 17 ms |
| `export_tiff` (9 maps) | 5 ms | 2 ms |

Except `measure` for scan A, these were taken while memory was short, so they are upper estimates.

## 7. Repeatability and tests

- Fifteen full runs (scan A with 1, 2 and 4 processes, scan B with 4) gave arrays bit for bit identical to the saved
  result: `origin`, `G`, `n_peaks`, `resid`, `i0` and the stored spots.
- The medians of ε11, ε22, ε12 and rotation over valid points are 0.0000 in both scans, so strain really is relative
  to the median lattice of the scan.
- On exact spot positions the fit is accurate to 1e-13 px.† The centroid has no noticeable dependence on the position
  inside a pixel (±0.005 px)†; on real spots of scan B
  the pull towards whole pixels reaches 2.3 % of the offset (section 3). No fit shifted by a whole lattice node was found.†
- Apart from a basic check of the two measured samples, the tests in `tests/` use synthetic patterns with known strain. Most have bright spots on a flat background (misfit
  0.11 px in the pipeline test, 0.31 px in real data). Only the sample scan has a diffuse background. No test checks
  the displacement of weak spots.

## 8. Limitations

- Strain at a single point carries an error of about 0.3 % (A) and 0.5 % (B), comparable with the structure in
  the maps. Rotation and averages over grains suffer much less.
- Strain in scan B rests on a median of 7 spots per pattern; read its maps with particular care, above all differences
  between bright and weak regions.
- Each map is in the axes of its own scan. Scan B was taken with a scan rotation of 90°, so its maps are a quarter turn
  from those of scan A. They are not rotated.
- One lattice is fitted per pattern. Grains rotated by more than about 7–10° from the reference
  are not fitted correctly: most of their points are left out, but some
  get a wrong lattice that passes the quality check.
  See [architecture.md](architecture.md) for these and other limits of the code.

What might improve the strain maps:

1. **Fit a Gaussian together with a sloping background** instead of taking a centroid. Judge it by the displacement in
   fig. 4, the brightness leakage and the error of one point; the correlation of the halves alone misleads, because a
   shared brightness bias raises it.
2. **Measure differently:** a longer camera length at the same convergence, so that the edge of the disk is resolved;
   precession of the beam; or more excited reflections.
3. **For absolute `d`:** identify the material, or measure a known standard at the same camera lengths.

## 9. Not verified

- What causes the displacement of weak spots that remains after subtracting a background plane, and whether a fit of a
  Gaussian with a plane removes it.
- Which regions of the strain maps show real strain.
- The material of the specimen and the origin of the SAED images.
- The rotation between the scan axes and the diffraction pattern. Strain in detector axes is therefore not strain in
  specimen axes.
- The direction of the quarter turn between the maps of scan B and scan A. The drift of the direct beam across the scan
  suggests 90° clockwise, but that is indirect evidence.
- Any other computer than the one above.
- Whether ImageJ, DigitalMicrograph and HyperSpy read the exported TIFF files correctly.
- The grain map on a continuously bent crystal.
