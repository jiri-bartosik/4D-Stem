"""Figures: colour scales of the scan maps, grains, single patterns."""

from pathlib import Path

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

import strain4d
from strain4d.analysis import print_table, segment_grains, show_grains
from strain4d.detect import analyze_frame, plot_maps, show_frame


def test_sparse_mask_is_not_clipped():
    """A mask with fewer than 1 % of points set must still span 0 to 1, not collapse to a single colour."""
    import matplotlib.pyplot as plt

    mask = np.zeros((40, 40))
    mask[3, 5] = 1.0
    plot_maps([mask, np.zeros((40, 40))], titles=["mask", "constant"], units="", diverging=False)
    images = [ax.images[0] for ax in plt.gcf().axes if ax.images]
    assert images[0].get_clim() == (0.0, 1.0)
    assert images[1].get_clim()[1] > images[1].get_clim()[0]
    plt.close("all")


def test_figures_and_table(capsys):
    """The remaining figures and the table can be drawn from a real result."""
    import matplotlib.pyplot as plt

    sample = Path(__file__).resolve().parent.parent / "data" / "sample" / "measured_a.mrc"
    scan = strain4d.analyze(sample, n_jobs=1)
    labels, table = scan.grains()
    _, boundaries = segment_grains(scan["rot_deg"], scan["valid"])
    axes = show_grains(labels, boundaries, scan["bf"], scan.scan_step_nm)
    assert len(axes) == 2 and axes[0].images[0].get_extent()[1] == pytest.approx(32 * scan.scan_step_nm)
    with strain4d.load4dmrc(sample) as data:
        peaks, fit = analyze_frame(data.data[500], scan.origin, scan.G)
        show_frame(data.data[500], peaks, fit, scan.dq_nm)
    print_table(table)
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 1 + len(table) and lines[0].split()[0] == "grain"
    plt.close("all")
