"""Images -> process() on a memmap with worker processes -> measure()."""

import numpy as np

from strain4d.detect import measure, process
from synthetic import G_REF, N_REF, ORIGIN, SCAN, as_memmap, crystal_frame, synthetic_frames, true_deformation


def test_pipeline(tmp_path):
    data = as_memmap(tmp_path / "synthetic.raw", synthetic_frames(np.random.default_rng(1)))
    result = process(data, ORIGIN, G_REF, chunk=50, n_jobs=2, progress=False)

    ref_mask = (np.arange(len(data)) < N_REF).reshape(SCAN)
    maps = measure(result, SCAN, dq_nm=0.1724, ref_mask=ref_mask)
    frac = maps["valid"].mean()
    assert frac > 0.9, f"only {frac:.0%} of frames fitted"

    strained = ~ref_mask & maps["valid"]
    for key, want in crystal_frame(true_deformation(), G_REF).items():
        got = float(np.nanmedian(maps[key][strained]))
        assert abs(got - want) < 0.1, (key, got, want)  # percent strain, or degrees for the rotation
