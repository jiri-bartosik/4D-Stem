"""Strain, lattice rotation and grain maps from 4D-STEM diffraction scans.

    import strain4d

    scan = strain4d.analyze("scan.mrc")
    scan["e11_pct"], scan["rot_deg"]        # maps, relative to the median lattice of the scan
    labels, table = scan.grains()

The single steps are load4dmrc -> reference_lattice -> process -> measure; everything that works on their
results is in strain4d.analysis.
"""

from importlib.metadata import PackageNotFoundError, version

from .analysis import (
    correct_distortion,
    estimate_distortion,
    export_csv,
    export_tiff,
    flag_outliers,
    grain_table,
    index_peaks,
    neighbour_noise,
    reflection_maps,
    segment_grains,
    show_grains,
    uncertainty_maps,
)
from .detect import (
    PROCESS_DEFAULTS,
    analyze_frame,
    fit_lattice,
    load_matching_result,
    load_result,
    measure,
    median_smooth,
    plot_maps,
    process,
    reference_lattice,
    save_result,
    show_frame,
)
from .detect import detect as detect_spots
from .io import load4dmrc
from .scan import StrainResult, analyze

try:
    __version__ = version("strain4d")
except PackageNotFoundError:  # used from the source folder without installing
    __version__ = "0+unknown"

__all__ = [
    "PROCESS_DEFAULTS", "StrainResult", "analyze", "analyze_frame", "correct_distortion", "detect_spots",
    "estimate_distortion", "export_csv", "export_tiff", "fit_lattice", "flag_outliers", "grain_table", "index_peaks",
    "load4dmrc", "load_matching_result", "load_result", "measure", "median_smooth", "neighbour_noise", "plot_maps",
    "process", "reference_lattice", "reflection_maps", "save_result", "segment_grains", "show_frame", "show_grains",
    "uncertainty_maps",
]
