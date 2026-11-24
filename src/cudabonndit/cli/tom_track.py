"""tom-track: BONNDIT's TOM tracking (pure TOM or TOM-regularized DeepReg, Gruen et al. 2025) and UKF LowRank
tracking on GPU or CPU.

    tom-track --rank2 rank-2.nrrd --fodf odf.nrrd --wm wm.nrrd --tom AF_left.nii.gz --seeds AF_left_mask.nii.gz \
        --seed-count 10000 --mode deepreg -o AF_left.tck
    tom-track ... --tom tractseg_order8/TOM --seeds tractseg_order8/bundle_segmentations -o out_dir    # all bundles

Equivalent prob-tracking call (bonndit >= f1fadb5): --infile rank-2.nrrd --data odf.nrrd --wmvolume wm.nrrd --ref <TOM>
--seedpoints <mask> --seed_count N --interpolation TractSeg -prob TractSeg --mu 2 (deepreg) or --interpolation
TOM (tom) --sw 0.5 --sw_save 2 --wmmin 0.3 --min_len 0, followed by tckedit -minlength (--min-length). Validated
step by step and per tract against bonndit (validation/). --tom / --seeds may be directories: then every
<bundle>.nii.gz in --tom is tracked with the seed mask of the same name, into -o/<bundle>.tck, loading the
fODF once.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from cudabonndit.deepreg import TrackingData, save_tck, seeds_from_mask, track


def streamline_lengths(sl):
    if not len(sl):
        return np.zeros(0)
    counts = np.array([len(s) for s in sl])
    data = np.concatenate(sl)
    seg = np.r_[np.linalg.norm(np.diff(data, axis=0), axis=1), 0.0]
    offsets = np.r_[0, np.cumsum(counts)]
    seg[offsets[1:-1] - 1] = 0.0
    return np.add.reduceat(seg, offsets[:-1])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rank2", type=Path, required=True, help="rank-2.nrrd (grid, seed direction)")
    p.add_argument("--fodf", type=Path, required=True, help="odf.nrrd (order 4, 16 channels)")
    p.add_argument("--wm", type=Path, required=True, help="WM density (nrrd / nii.gz)")
    p.add_argument("--tom", type=Path, help="TOM NIfTI or directory of them (not used by --mode ukf)")
    p.add_argument("--seeds", type=Path, required=True, help="seed mask (> 0.3) NIfTI/NRRD, or directory")
    p.add_argument("--seed-count", type=int, default=10000)
    p.add_argument("--mode", choices=["deepreg", "tom", "ukf"], default="deepreg",
                   help="ukf: prob-tracking --ukf LowRank -prob Gaussian (whole-brain; see also fast-track)")
    p.add_argument("--mu", type=float, default=2.0)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--dtype", choices=["float32", "float64"], default="float32")
    p.add_argument("--sw", type=float, default=0.5, help="step width (mm)")
    p.add_argument("--sw-save", type=int, default=2)
    p.add_argument("--wmmin", type=float, default=0.3)
    p.add_argument("--max-angle", type=float, default=130.0, help="curvature over the last 30 mm (deg)")
    p.add_argument("--max-steps", type=int, default=300, help="steps per direction (prob-tracking --mtlength)")
    p.add_argument("--min-length", type=float, default=40.0, help="drop shorter streamlines (mm; 0: keep all)")
    p.add_argument("--seed", type=int, default=0, help="random seed for seeding")
    p.add_argument("-o", type=Path, required=True)
    args = p.parse_args(argv)

    if args.mode != "ukf" and args.tom is None:
        p.error("--tom is required for --mode deepreg / tom")
    if args.tom is not None and args.tom.is_dir():
        toms = sorted(args.tom.glob("*.nii.gz"))
        jobs = [(t, args.seeds / t.name, args.o / t.name.replace(".nii.gz", ".tck")) for t in toms]
        args.o.mkdir(parents=True, exist_ok=True)
    else:
        jobs = [(None if args.mode == "ukf" else args.tom, args.seeds, args.o)]
    data = TrackingData.load(args.rank2, args.fodf, jobs[0][0], args.wm)
    rng = np.random.default_rng(args.seed)
    for tom, mask, out in jobs:
        start = time.time()
        if tom is not None and tom != jobs[0][0]:
            data = _swap_tom(data, tom)
        seeds = seeds_from_mask(mask, args.seed_count, rng)
        sl = track(data, seeds, mode=args.mode, device=args.device, dtype=np.dtype(args.dtype), mu=args.mu,
                   wmmin=args.wmmin, step=args.sw, max_angle=args.max_angle,
                   max_steps=args.max_steps, sw_save=args.sw_save, rng_seed=args.seed) if len(seeds) else []
        if args.min_length > 0 and len(sl):
            keep = streamline_lengths(sl) >= args.min_length
            sl = [s for s, k in zip(sl, keep) if k]
        save_tck(sl, out)
        info = {"seeds": int(len(seeds)), "streamlines": len(sl), "seconds": round(time.time() - start, 2),
                **{k: v for k, v in vars(args).items() if k in ("mode", "mu", "device", "dtype", "min_length")}}
        out.with_suffix(".json").write_text(json.dumps(info) + "\n")
        print(f"{out.name}: {len(sl)} streamlines from {len(seeds)} seeds in {info['seconds']} s", flush=True)


def _swap_tom(data, tom):
    import nibabel as nib

    img = nib.load(str(tom))
    if not np.allclose(img.affine, data.affine_vf, atol=1e-3):
        raise ValueError(f"TOM {tom} is not on the fODF grid")
    data.tom = np.asarray(img.dataobj, dtype=np.float64)
    return data


if __name__ == "__main__":
    main()
