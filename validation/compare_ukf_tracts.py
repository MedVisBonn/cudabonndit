"""Whole-brain comparison of cudabonndit's UKF LowRank tracking with BONNDIT prob-tracking (--ukf LowRank),
against BONNDIT's own run-to-run variability.

    PYTHONPATH=src python validation/compare_ukf_tracts.py --dwi <dwi> --bonndit-chunks chunk0.tck ... chunk9.tck \
        --seeds-per-chunk 4000

Reference: 10 BONNDIT runs of --seeds-per-chunk WM seeds each (hemitracts' settings, streamlines >= 40 mm);
chunks 0-4 vs 5-9 give the noise floor. The port tracks the same number of WM seeds twice (GPU float32) and
once in float64. Measures as compare_tracts.py: yield, mean length, density overlap, MDF < 5 mm shares.
"""

import argparse
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_tracts import lengths, pair_stats  # noqa: E402
from cudabonndit.deepreg import TrackingData, seeds_from_mask, track  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dwi", type=Path, required=True)
    parser.add_argument("--bonndit-chunks", type=Path, nargs=10, required=True)
    parser.add_argument("--seeds-per-chunk", type=int, default=4000)
    args = parser.parse_args()
    pre = args.dwi / "preprocessing"
    data = TrackingData.load(pre / "rank-2.nrrd", pre / "odf.nrrd", None, pre / "wm.nrrd")
    inv, shape = np.linalg.inv(data.affine_vf), data.fodf.shape[:3]
    load = lambda paths: [s for p in paths for s in nib.streamlines.load(p).streamlines]
    half = 5 * args.seeds_per_chunk
    sets = {"bonndit_1": load(args.bonndit_chunks[:5]), "bonndit_2": load(args.bonndit_chunks[5:])}
    rng = np.random.default_rng(0)
    for name, dtype, seed in [("port_f32_1", np.float32, 1), ("port_f32_2", np.float32, 2), ("port_f64", np.float64, 3)]:
        sl = track(data, seeds_from_mask(pre / "wm.nrrd", half, rng), mode="ukf", device="cuda", dtype=dtype,
                   rng_seed=seed, wmmin=0.3, step=0.5, sw_save=2)
        sets[name] = [s for s, L in zip(sl, lengths(sl)) if L >= 40]
    pairs = [("bonndit_1", "bonndit_2"), ("port_f32_1", "bonndit_1"), ("port_f32_2", "bonndit_2"),
             ("port_f32_1", "port_f32_2"), ("port_f64", "bonndit_1")]
    keys = ["yield_a", "yield_b", "length_a", "length_b", "density_overlap", "mdf_share_a", "mdf_share_b"]
    print(f"{'pair':<26}" + "".join(f"{k:>15}" for k in keys))
    for x, y in pairs:
        r = pair_stats(sets[x], sets[y], half, half, inv, shape, "cuda")
        print(f"{x + ' vs ' + y:<26}" + "".join(f"{r[k]:>15.3f}" for k in keys))


if __name__ == "__main__":
    main()
