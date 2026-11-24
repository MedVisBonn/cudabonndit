"""BONNDIT reference objects for validating cudabonndit's DeepReg / TOM tracking.

Runs prob-tracking's own argument handling (so data, TOM, WM mask and parameters are loaded exactly as in a
real run) with bonndit.tracking.tracking_prob.tracking_all replaced by a function that captures its
arguments, then builds the direction getter / interpolation exactly as tracking_all does. Step through it
with bonndit_oracle.interpolate / main_dir. Needs the hemitracts env with the MKL 2025 runtime preloaded
(LD_PRELOAD / LD_LIBRARY_PATH, see TractceiverIO/baselines/track_tom.py).
"""

import runpy
import sys
from pathlib import Path

import numpy as np

PROB_TRACKING = Path.home() / ".miniforge/envs/hemitracts/bin/prob-tracking"


def captured_arguments(argv):
    """prob-tracking's tracking_all arguments for the command line argv (no tracking is run)."""
    import bonndit.tracking.tracking_prob as tp

    captured = {}

    def capture(vector_field, wm_mask, tracking_parameters, postprocessing, ukf_parameters, trilinear_parameters,
                logging, saving, tck):
        captured.update(vector_field=vector_field, wm_mask=wm_mask, tracking_parameters=tracking_parameters,
                        postprocessing=postprocessing, ukf_parameters=ukf_parameters,
                        trilinear_parameters=trilinear_parameters, saving=saving)
        return [], []

    original = tp.tracking_all
    tp.tracking_all = capture
    old_argv = sys.argv
    try:
        sys.argv = ["prob-tracking", *map(str, argv)]
        try:
            runpy.run_path(str(PROB_TRACKING), run_name="__main__")
        except SystemExit:
            pass
    finally:
        tp.tracking_all = original
        sys.argv = old_argv
    if not captured:
        raise RuntimeError("prob-tracking did not reach tracking_all")
    return captured


def build(captured):
    """(interpolation, direction getter) as bonndit.tracking.tracking_prob.tracking_all builds them."""
    from bonndit.tracking.alignedDirection import TractSegGetter
    from bonndit.tracking.interpolation import DeepReg, TomReg

    p = captured["tracking_parameters"]
    vf = np.float64(captured["vector_field"])
    grid = np.array(vf.shape, dtype=np.int32)[2:5]
    if p["ukf"] == "LowRank":
        from bonndit.tracking.alignedDirection import Gaussian
        from bonndit.tracking.interpolation import UKFFodf

        getter = Gaussian(0, p["variance"])
        return UKFFodf(vf, grid, getter, **captured["ukf_parameters"]), getter
    getter = TractSegGetter(**p)
    if p["interpolation"] == "TractSeg":
        interp = DeepReg(vf, grid, getter, **p)
    elif p["interpolation"] == "TOM":
        interp = TomReg(vf, grid, getter, **p)
    else:
        raise ValueError(p["interpolation"])
    return interp, getter


def argv_for(preproc, tom, seeds, mu=2.0, mode="TractSeg", wm=None, out="/dev/null"):
    preproc = Path(preproc)
    if mode == "UKF":   # hemitracts' UKF LowRank call (tractography/04_tracking.sh)
        return ["--i", preproc, "--infile", preproc / "rank-2.nrrd", "--seedpoints", seeds, "--seed_count", "1",
                "--o", out, "--features", "seedpoint", "--ukf_mnoise", "0.006", "--ukf_pnoise", "0.005", "0.005",
                "0.005", "0.1", "--ukf", "LowRank", "--ukf_fodf_order", "4", "--ukf_data", preproc / "odf.nrrd",
                "--ukf_dim_model", "8", "--sw_save", "2", "--sw", "0.5", "--samples", "1", "--min_len", "0",
                "--wmmin", "0.3", "--wmvolume", wm or preproc / "wm.nrrd"]
    mode_args = ["--interpolation", "TractSeg", "-prob", "TractSeg", "--mu", str(mu)] if mode == "TractSeg" \
        else ["--interpolation", "TOM"]
    return ["--i", preproc, "--infile", preproc / "rank-2.nrrd", "--data", preproc / "odf.nrrd",
            "--seedpoints", seeds, "--seed_count", "1", "--o", out, "--features", "seedpoint", *mode_args,
            "--sw_save", "2", "--sw", "0.5", "--samples", "1", "--min_len", "0", "--wmmin", "0.3",
            "--wmvolume", wm or preproc / "wm.nrrd", "--ref", tom]
