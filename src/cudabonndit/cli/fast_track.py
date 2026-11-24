import argparse

import nibabel as nib
import nrrd
import numpy as np
import torch as T

from cudabonndit.cuda_tracking import (
    DirectionGetterLowRank,
    DirectionGetterLowRankReg,
    DirectionGetterUKF,
    DirectionGetterUKFLowRankLegacy,
    DirectionGetterPeakSearch,
    Interpolator,
    KalmanDirectionFilter,
    Tracking,
    Trafo,
    UKFLowRankLegacyConfig,
    UKFDirectionFilter,
    UKFDirectionGetterConfig,
    Validator,
)
from cudabonndit.cuda_tracking import DirectionSelectorProbabilistic, DirectionSelectorRegularized


def create_affine_nrrd(meta):
    affine = T.zeros((4, 4))
    affine[:3, :3] = T.tensor(meta["space directions"][-3:, -3:].T)
    affine[:3, 3] = T.tensor(meta["space origin"])
    affine[3, 3] = 1
    return affine


def load_nrrd(filename):
    data, meta = nrrd.read(filename)
    data = np.rollaxis(data, 0, 4)
    data = data[..., 1:]
    affine = create_affine_nrrd(meta)
    affine = Trafo(affine)
    return Interpolator(data, affine)


def load_nrrd_normal(filename):
    data, meta = nrrd.read(filename)
    affine = create_affine_nrrd(meta)
    affine = Trafo(affine)
    return Interpolator(data, affine)


def load_rank_nrrd(filename):
    """Load bonndit-style rank field (e.g. rank3.nrrd) as channels-last for Interpolator.

    Expected NRRD shape is (4, rank, X, Y, Z) (or same with XYZ permuted as stored).
    Output channels are laid out as [lambda_0..lambda_{r-1}, x_0.., y_0.., z_0..] (4*rank).
    """
    data, meta = nrrd.read(filename)
    if data.ndim != 5:
        raise SystemExit(f"Rank field must be 5D (got shape {data.shape})")
    if data.shape[0] != 4:
        raise SystemExit(f"Rank field first axis must be 4 (got {data.shape[0]})")

    # Move (4, rank, ...) -> (..., 4, rank)
    d = np.moveaxis(data, (0, 1), (-2, -1))
    lam = d[..., 0, :]
    dx = d[..., 1, :]
    dy = d[..., 2, :]
    dz = d[..., 3, :]
    out = np.concatenate([lam, dx, dy, dz], axis=-1)

    affine = create_affine_nrrd(meta)
    affine = Trafo(affine)
    return Interpolator(out, affine)


def load_nibabel(filename):
    if not filename:
        return None
    img = nib.load(filename)
    return Interpolator(img.get_fdata(), Trafo(img.affine))


def load_wm(filename):
    if filename.endswith(".nii.gz"):
        return load_nibabel(filename)
    if filename.endswith(".nrrd"):
        return load_nrrd_normal(filename)
    raise SystemExit("Unknown file format")


def load_nibabel_ref(filename):
    if not filename:
        return None
    img = nib.load(filename)
    data = img.get_fdata()
    nrm = np.linalg.norm(data, axis=-1, keepdims=True)
    data = np.divide(data, nrm, out=np.zeros_like(data), where=nrm != 0)
    return Interpolator(data, Trafo(img.affine))


def load_seedfile(filename):
    if filename.endswith(".pts"):
        data = np.loadtxt(filename)
        if data.ndim == 2 and data.shape[1] == 3:
            data = np.hstack([data, np.ones((data.shape[0], 1))])
        return data
    if filename.endswith(".nrrd"):
        data, meta = nrrd.read(filename)
        data = np.array(np.where(data > 0.5))
        data = np.vstack([data, np.ones([1, data.shape[1]])]).T
        affine = create_affine_nrrd(meta)
        data = np.dot(affine, data.T).T
        return data
    raise SystemExit("Unknown seed file format")


def _ported_ukf_requested(argv):
    """--ukf_model lowrank runs the bonndit-validated Numba UKF (cudabonndit.deepreg, mode ukf) unless
    --ukf_impl torch selects the earlier torch implementation."""
    joined = " ".join(argv)
    lowrank = "--ukf_model lowrank" in joined or "--ukf_model=lowrank" in joined
    return lowrank and "--ukf_impl torch" not in joined and "--ukf_impl=torch" not in joined


def run_ported_ukf(argv):
    """fast-track --ukf_model lowrank with prob-tracking's UKF LowRank semantics (validated step by step against
    bonndit, see validation/): seeds drawn from the seed mask (> 0.3) with replacement plus uniform +-0.5 mm
    jitter (--samples seeds; default: one per mask voxel), state from the rank field at the voxel below the seed,
    Gaussian direction selection (sigma --var deg, angles < 50 deg), WM > --wmmin, curvature <= --max_angle over
    30 mm, --mtlength steps per direction. Streamlines shorter than --min_length mm are dropped."""
    import time
    from pathlib import Path

    from cudabonndit.cli.tom_track import streamline_lengths
    from cudabonndit.deepreg import TrackingData, save_tck, seeds_from_mask, track

    p = argparse.ArgumentParser(prog="fast-track --ukf_model lowrank", description=run_ported_ukf.__doc__)
    p.add_argument("--fodf_field", required=True, help="odf.nrrd (order 4)")
    p.add_argument("--ukf_vector_field", "--infile", dest="rank", required=True, help="rank-k.nrrd (k <= 3)")
    p.add_argument("--wmregion", required=True)
    p.add_argument("--seedfile", help="seed mask (nrrd / nii.gz) or .pts; default: --wmregion")
    p.add_argument("--samples", type=int, help="number of seeds (default: one per seed-mask voxel)")
    p.add_argument("--step_size", type=float, default=0.5)
    p.add_argument("--min_length", type=float, default=20.0)
    p.add_argument("--wmmin", type=float, default=0.15, help="prob-tracking --wmmin (default 0.15)")
    p.add_argument("--max_angle", type=float, default=130.0, help="curvature over the last 30 mm (deg)")
    p.add_argument("--mtlength", type=int, default=300, help="steps per direction")
    p.add_argument("--sw_save", type=int, default=1)
    p.add_argument("--var", type=float, default=1.0, help="Gaussian selection sigma (deg; prob-tracking --var)")
    p.add_argument("--exp", type=float, default=0.0, help="Gaussian selection expectation (deg)")
    p.add_argument("--ukf_pnoise", type=float, nargs=4, default=[0.005, 0.005, 0.005, 0.1])
    p.add_argument("--ukf_mnoise", type=float, default=0.006)
    p.add_argument("--ukf_lowrank_kappa", type=float, default=0.03)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--dtype", choices=["float32", "float64"], default="float32")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("-o", required=True)
    args, ignored = p.parse_known_args(argv)
    ignored = [a for a in ignored if a.startswith("--") and a not in ("--ukf_model", "--ukf_impl")]
    if ignored:
        print(f"[fast-track] ported UKF LowRank ignores: {' '.join(ignored)}")
    start = time.time()
    data = TrackingData.load(args.rank, args.fodf_field, None, args.wmregion)
    rng = np.random.default_rng(args.seed)
    seedfile = args.seedfile or args.wmregion
    if seedfile.endswith(".pts"):
        pts = np.loadtxt(seedfile)[:, :3]
        seeds = pts + rng.uniform(-0.5, 0.5, size=pts.shape)
    else:
        if args.samples is None:
            mask = nrrd.read(seedfile)[0] if seedfile.endswith(".nrrd") else nib.load(seedfile).get_fdata()
            args.samples = int((mask > 0.3).sum())
        seeds = seeds_from_mask(seedfile, args.samples, rng)
    sl = track(data, seeds, mode="ukf", device=args.device, dtype=np.dtype(args.dtype), max_steps=args.mtlength,
               sw_save=args.sw_save, rng_seed=args.seed, wmmin=args.wmmin, step=args.step_size,
               max_angle=args.max_angle, mnoise=args.ukf_mnoise, pnoise=tuple(args.ukf_pnoise),
               kappa=args.ukf_lowrank_kappa, sel_sigma=args.var, sel_exp=args.exp)
    if args.min_length > 0 and len(sl):
        keep = streamline_lengths(sl) >= args.min_length
        sl = [s for s, k in zip(sl, keep) if k]
    save_tck(sl, Path(args.o))
    print(f"[fast-track] UKF LowRank (ported): {len(sl)} streamlines from {len(seeds)} seeds in "
          f"{time.time() - start:.1f} s -> {args.o}")


def main(argv=None):
    import sys

    argv = sys.argv[1:] if argv is None else list(argv)
    if _ported_ukf_requested(argv):
        return run_ported_ukf(argv)
    parser = argparse.ArgumentParser(prog="fast-track")
    parser.add_argument("--ukf_impl", choices=["numba", "torch"], default="numba",
                        help="--ukf_model lowrank: numba = bonndit-validated port (default), torch = earlier version")
    parser.add_argument(
        "--fodf_field",
        type=load_nrrd,
        required=True,
        help="FODF field file (NRRD format)",
    )
    parser.add_argument(
        "--reference_direction_field",
        type=load_nibabel_ref,
        required=False,
        help="Reference direction field file (NIfTI format)",
    )
    parser.add_argument("--wmregion", type=load_wm, required=True, help="fast pve2 mask")
    parser.add_argument(
        "--seedfile",
        type=load_seedfile,
        required=False,
        help="Seed file (.pts) or (NRRD format)",
    )
    parser.add_argument(
        "--end_region_files",
        type=load_nibabel,
        nargs="+",
        help="End region files (NIfTI format)",
    )

    parser.add_argument("--model", required=False, help="Weights of the model pth file")
    parser.add_argument("--regularized_model", required=False, help="Regularized model pth file")

    parser.add_argument(
        "--ukf_model",
        choices=["none", "fodf", "watson", "bingham", "lowrank"],
        default="none",
        help="Use observation-model UKF direction getter (default: none). 'lowrank': bonndit-validated UKF LowRank (cudabonndit.deepreg; --ukf_impl torch: earlier torch version).",
    )
    parser.add_argument("--ukf_rank", type=int, default=3, help="UKF model rank/components (default: 3)")
    parser.add_argument("--ukf_order", type=int, choices=[4, 6], default=4, help="UKF model tensor order (default: 4)")
    parser.add_argument(
        "--ukf_fodf_order",
        dest="ukf_order",
        type=int,
        choices=[4, 6],
        default=4,
        help="Alias for --ukf_order (prob-tracking compatibility)",
    )
    parser.add_argument("--ukf_samples", type=int, default=64, help="UKF sampled obs size for watson/bingham (default: 64)")
    parser.add_argument("--ukf_q", type=float, default=1e-4, help="UKF process noise (default: 1e-4)")
    parser.add_argument("--ukf_r", type=float, default=1e-2, help="UKF measurement noise (default: 1e-2)")
    parser.add_argument("--ukf_p0", type=float, default=1e-1, help="UKF initial covariance scale (default: 1e-1)")
    parser.add_argument("--ukf_alpha", type=float, default=1e-3, help="UKF alpha (spread)")
    parser.add_argument("--ukf_beta", type=float, default=2.0, help="UKF beta (Gaussian optimal = 2)")
    parser.add_argument("--ukf_kappa", type=float, default=0.0, help="UKF kappa")

    # Legacy UKF LowRank (bonndit prob-tracking --ukf LowRank) parameters
    parser.add_argument(
        "--ukf_vector_field",
        type=load_rank_nrrd,
        required=False,
        help="Rank vector field NRRD (e.g. rank3.nrrd) required for --ukf_model lowrank",
    )
    parser.add_argument(
        "--infile",
        dest="ukf_vector_field",
        type=load_rank_nrrd,
        required=False,
        help="Alias for --ukf_vector_field (prob-tracking compatibility)",
    )
    parser.add_argument(
        "--ukf_dim_model",
        type=int,
        default=None,
        help="LowRank UKF dim_model (default: 4*ukf_rank)",
    )
    parser.add_argument(
        "--ukf_pnoise",
        type=float,
        nargs=4,
        default=[0.005, 0.005, 0.005, 0.1],
        help="LowRank UKF process noise base vector (4 floats, repeated along diagonal)",
    )
    parser.add_argument(
        "--ukf_mnoise",
        type=float,
        default=0.006,
        help="LowRank UKF measurement noise (scalar, default: 0.006)",
    )
    parser.add_argument(
        "--ukf_lowrank_kappa",
        type=float,
        default=0.03,
        help="LowRank UKF kappa (legacy convex weights, default: 0.03)",
    )
    parser.add_argument(
        "--ukf_lowrank_p0",
        type=float,
        default=0.01,
        help="LowRank UKF initial covariance scale (default: 0.01)",
    )

    parser.add_argument(
        "--kalman",
        action="store_true",
        help="Enable GPU Kalman direction filtering (Numba CUDA kernel)",
    )
    parser.add_argument(
        "--kalman_mode",
        choices=["ukf", "linear"],
        default="ukf",
        help="Kalman filter mode (default: ukf)",
    )
    parser.add_argument("--kalman_q", type=float, default=1e-4, help="Kalman process noise (scalar, direction space)")
    parser.add_argument("--kalman_r", type=float, default=1e-2, help="Kalman measurement noise (scalar, direction space)")
    parser.add_argument('--kalman_p0', type=float, default=0.1, help='Kalman initial covariance scale (scalar, default: 0.1)')
    
    # Tracking parameters
    parser.add_argument('--step_size', type=float, default=0.5, help='Step size in mm (default: 0.5)')
    parser.add_argument('--angle', type=float, default=65.0, help='Maximum angle in degrees (default: 60.0)')
    parser.add_argument('--min_length', type=float, default=20.0, help='Minimum length in mm (default: 20.0)')
    parser.add_argument('--max_length', type=float, default=200.0, help='Maximum length in mm (default: 200.0)')

    parser.add_argument('--samples', type=int, help='Samples')
    parser.add_argument("-o", required=True, help="output path")

    args = parser.parse_args(argv)

    fodfs = args.fodf_field
    ref_dirs = args.reference_direction_field

    seeds = args.seedfile
    
    if seeds is None:
        print("No seed file provided, seeding in the whole WM region.")
        interp = args.wmregion
        # Get mask data from GPU
        mask = interp.data[0, 0] > 0
        # Get indices (Z, Y, X) of non-zero voxels
        indices = T.nonzero(mask, as_tuple=False)
        # Convert (z, y, x) to (x, y, z)
        indices_xyz = T.flip(indices, [1]).float()
        
        # Homogeneous coordinates
        ones = T.ones((indices_xyz.shape[0], 1), device=indices_xyz.device, dtype=indices_xyz.dtype)
        seeds_vox = T.cat([indices_xyz, ones], dim=1)
        
        # Transform Vox -> World
        # interp.trafo.affine is World -> Vox
        vox2world = T.linalg.inv(interp.trafo.affine)
        seeds_world = (vox2world @ seeds_vox.T).T
        
        seeds = seeds_world.cpu().numpy()

    if args.samples:
        if args.samples < seeds.shape[0]:
            # Downsample: pick unique subset
            draws = np.random.choice(seeds.shape[0], args.samples, replace=False)
            seeds = seeds[draws]
        elif args.samples > seeds.shape[0]:
            # Upsample: pick with replacement to reach target count
            draws = np.random.choice(seeds.shape[0], args.samples, replace=True)
            seeds = seeds[draws]
        
        noise = np.random.normal(size=seeds.shape) * 0.5
        if seeds.shape[1] == 4:
            noise[:, 3] = 0
        seeds += noise

    end_regions = args.end_region_files

    if args.ukf_model != "none" and (args.regularized_model or ref_dirs is not None):
        raise SystemExit(
            "--ukf_model currently supports only the non-regularized path "
            "(no --regularized_model / --reference_direction_field)"
        )

    if args.ukf_model == "lowrank" and args.ukf_vector_field is None:
        raise SystemExit("--ukf_vector_field is required when --ukf_model lowrank")

    if args.ukf_model == "lowrank":
        # Strict parity convenience: infer rank from the provided rank-field (channels = 4 * rank).
        vf = args.ukf_vector_field
        channels = getattr(vf, "channels", None)
        if channels is None:
            # Fallback: infer from underlying tensor shape if available.
            data = getattr(vf, "data", None)
            if data is not None and hasattr(data, "shape"):
                channels = int(data.shape[1])
        if channels is None:
            raise SystemExit("Could not infer rank from --ukf_vector_field; expected an Interpolator-like object")
        if int(channels) % 4 != 0:
            raise SystemExit(f"LowRank vector field must have 4*k channels, got {channels}")

        inferred_rank = int(channels) // 4
        if int(args.ukf_rank) != inferred_rank:
            print(f"[fast-track] LowRank: inferred rank={inferred_rank} from vector field ({channels} channels); overriding --ukf_rank={args.ukf_rank}.")
        args.ukf_rank = inferred_rank

        # If dim_model not explicitly set, match the field rank.
        if args.ukf_dim_model is None:
            args.ukf_dim_model = 4 * inferred_rank

    if args.regularized_model and ref_dirs is not None:
        if args.model is None:
            raise SystemExit("--model is required for regularized model.")
        print("Using regularized model")
        dir_getter = DirectionGetterLowRankReg(args.regularized_model, ref_dirs, args.model, fodfs)
        dir_selector = DirectionSelectorRegularized(ref_dirs, 0.1)
    elif args.model is None:
        if args.ukf_model == "lowrank":
            print("Using the earlier torch UKF LowRank (--ukf_impl torch; not step-validated against prob-tracking)")
            dim_model = args.ukf_dim_model if args.ukf_dim_model is not None else 4 * int(args.ukf_rank)
            cfg = UKFLowRankLegacyConfig(
                order=int(args.ukf_order),
                dim_model=int(dim_model),
                pnoise=tuple(float(x) for x in args.ukf_pnoise),
                mnoise=float(args.ukf_mnoise),
                kappa=float(args.ukf_lowrank_kappa),
                p0=float(args.ukf_lowrank_p0),
            )
            dir_getter = DirectionGetterUKFLowRankLegacy(args.ukf_vector_field, fodfs, cfg)
        else:
            print("Using Peak Search Direction Getter (No DL Model)")
            dir_getter = DirectionGetterPeakSearch(fodfs)
        dir_selector = DirectionSelectorProbabilistic(0.1)
    else:
        print("Using non-regularized model")
        if args.ukf_model == "lowrank":
            print("Using the earlier torch UKF LowRank (--ukf_impl torch; not step-validated against prob-tracking)")
            dim_model = args.ukf_dim_model if args.ukf_dim_model is not None else 4 * int(args.ukf_rank)
            cfg = UKFLowRankLegacyConfig(
                order=int(args.ukf_order),
                dim_model=int(dim_model),
                pnoise=tuple(float(x) for x in args.ukf_pnoise),
                mnoise=float(args.ukf_mnoise),
                kappa=float(args.ukf_lowrank_kappa),
                p0=float(args.ukf_lowrank_p0),
            )
            dir_getter = DirectionGetterUKFLowRankLegacy(args.ukf_vector_field, fodfs, cfg)
        elif args.ukf_model != "none":
            cfg = UKFDirectionGetterConfig(
                model=args.ukf_model,
                rank=args.ukf_rank,
                order=args.ukf_order,
                samples=args.ukf_samples,
                q=args.ukf_q,
                r=args.ukf_r,
                p0=args.ukf_p0,
                alpha=args.ukf_alpha,
                beta=args.ukf_beta,
                kappa=args.ukf_kappa,
            )
            dir_getter = DirectionGetterUKF(args.model, fodfs, cfg)
        else:
            dir_getter = DirectionGetterLowRank(args.model, fodfs)
        dir_selector = DirectionSelectorProbabilistic(0.1)

    dir_filter = None
    if args.kalman:
        if args.kalman_mode == "linear":
            dir_filter = KalmanDirectionFilter(q=args.kalman_q, r=args.kalman_r, p0=args.kalman_p0)
        else:
            dir_filter = UKFDirectionFilter(
                q=args.kalman_q,
                r=args.kalman_r,
                p0=args.kalman_p0,
                alpha=args.ukf_alpha,
                beta=args.ukf_beta,
                kappa=args.ukf_kappa,
            )

    tracking_stopper = Validator(
        seeds,
        args.wmregion,
        **dict(fodfs=fodfs, DirValidator=True, TractSegValidator=True, StoppingRegions=end_regions, max_angle=args.angle),
    )
    tracker = Tracking(
        dir_getter, 
        dir_selector, 
        tracking_stopper, 
        seeds, 
        args.o, 
        dirFilter=dir_filter,
        step_size=args.step_size,
        min_length=args.min_length,
        max_length=args.max_length
    )

    tracker.create_tractogram()
    tracker.save()


if __name__ == "__main__":
    main()
