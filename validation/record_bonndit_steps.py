"""Record BONNDIT DeepReg / TomReg steps (inputs and outputs) for the step-level comparison with cudabonndit.

    python validation/record_bonndit_steps.py --dwi <dwi> --bundle AF_left --seeds 300 --out steps.npz [--mode TractSeg]

Runs in the hemitracts env (bonndit, MKL 2025 runtime preloaded) with bonndit_oracle built. Seeds are drawn
from TractSeg's order-8 bundle mask; each seed is walked in both directions with bonndit's own interpolate()
(main_dir for the seed direction, Euler steps of 0.5 mm with bonndit's sign handling) for up to --max-steps
steps or until bonndit stops. Saved per step: point, old_dir, restart (step index), low-rank state before
(the warm start) -> info, next_dir, low-rank state after, the interpolated TOM direction.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bonndit_oracle as bo  # noqa: E402
from bonndit_reference import argv_for, build, captured_arguments  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dwi", type=Path, required=True)
    parser.add_argument("--bundle", default="AF_left")
    parser.add_argument("--seeds", type=int, default=300)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--mode", default="TractSeg", choices=["TractSeg", "TOM", "UKF"])
    parser.add_argument("--mu", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    tom = args.dwi / "tractseg_order8/TOM" / f"{args.bundle}.nii.gz"
    mask = args.dwi / "tractseg_order8/bundle_segmentations" / f"{args.bundle}.nii.gz"
    if args.mode == "UKF":     # whole-brain WM seeds, as the hemitracts runs
        mask = args.dwi / "preprocessing/wm.nrrd"
    cap = captured_arguments(argv_for(args.dwi / "preprocessing", tom, mask, mu=args.mu, mode=args.mode))
    interp, _ = build(cap)
    pool = np.asarray(cap["tracking_parameters"]["seeds"], dtype=np.float64)
    rng = np.random.default_rng(args.seed)
    seeds = pool[rng.integers(len(pool), size=args.seeds)] + rng.uniform(-0.5, 0.5, size=(args.seeds, 3))

    rec = {k: [] for k in ("seed_index", "half", "point", "old_dir", "restart", "lr_before", "info", "next_dir",
                           "lr_after", "ref_dir", "mean_before", "P_before", "mean_after", "P_after", "probability",
                           "test_vectors")}
    deepreg = args.mode == "TractSeg"
    ukf = args.mode == "UKF"
    d = 8
    for s, seed in enumerate(seeds):
        ok, d0 = bo.main_dir(interp, seed.copy())
        if not ok:
            continue
        for half in range(2):
            point, old = seed.copy(), (d0 if half == 0 else -d0).copy()
            for k in range(args.max_steps - 1):
                if old.sum() == 0:
                    break
                lr0 = bo.get_low_rank(interp) if deepreg else np.zeros(12)
                m0, P0 = bo.ukf_get_state(interp) if ukf else (np.zeros(d), np.zeros((d, d)))
                info, nxt = bo.interpolate(interp, point.copy(), old.copy(), k)
                m1, P1 = bo.ukf_get_state(interp) if ukf else (np.zeros(d), np.zeros((d, d)))
                prob, tv = bo.selector_state(interp) if ukf else (np.zeros(3), np.zeros((3, 3)))
                for key, val in (("mean_before", m0), ("P_before", P0), ("mean_after", m1), ("P_after", P1),
                                 ("probability", prob), ("test_vectors", tv)):
                    rec[key].append(val)
                rec["seed_index"].append(s)
                rec["half"].append(half)
                rec["point"].append(point.copy())
                rec["old_dir"].append(old.copy())
                rec["restart"].append(k)
                rec["lr_before"].append(lr0)
                rec["info"].append(info)
                rec["next_dir"].append(nxt)
                rec["lr_after"].append(bo.get_low_rank(interp) if deepreg else np.zeros(12))
                rec["ref_dir"].append(bo.get_ref_dir(interp) if deepreg else np.zeros(3))
                if info != 0 or nxt.sum() == 0 or not np.isfinite(nxt).all():
                    break
                if nxt @ old < 0:
                    nxt = -nxt
                old = nxt.copy()
                point = point + 0.5 * nxt / np.linalg.norm(nxt)
    np.savez(args.out, **{k: np.asarray(v) for k, v in rec.items()}, seeds=seeds, mode=args.mode, mu=args.mu,
             dwi=str(args.dwi), bundle=args.bundle)
    print(f"{len(rec['info'])} steps from {args.seeds} seeds -> {args.out}")


if __name__ == "__main__":
    main()
