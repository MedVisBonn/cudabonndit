"""Tract-level comparison of cudabonndit's TOM / DeepReg tracking with BONNDIT, against BONNDIT's own run-to-run
variability.

    PYTHONPATH=src python validation/compare_tracts.py --dwi <dwi> --bonndit-dir <dir with .<bundle>.chunkNNN.tck>
        [--mode deepreg] [--seeds-per-chunk 1000] [--out tracts.csv]

Reference: a BONNDIT prob-tracking run per bundle in 10 chunks of --seeds-per-chunk seeds each (bundle-mask
seeds, streamlines >= 40 mm; e.g. TractceiverIO/baselines/tracking_test.py). Its chunks 0-4 and 5-9 are two
independent runs with half the seeds: their difference is the noise floor. The port tracks the same number
of seeds twice (independent seeds; GPU float32) and once in float64. Per bundle and pair of sets: yield
(streamlines >= 40 mm per seed), mean length, density overlap (2 sum min(p, q) / (sum p + sum q) of the
normalised vertex densities on the fODF grid) and the two-way share of streamlines with a partner within
MDF < 5 mm (32 points). The port is comparable if port-vs-bonndit is within bonndit-vs-bonndit.
"""

import argparse
import csv
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cudabonndit.deepreg import TrackingData, seeds_from_mask, track  # noqa: E402


def lengths(sl):
    if not len(sl):
        return np.zeros(0)
    data = np.concatenate(sl)
    seg = np.r_[np.linalg.norm(np.diff(data, axis=0), axis=1), 0.0]
    offsets = np.r_[0, np.cumsum([len(s) for s in sl])]
    seg[offsets[1:-1] - 1] = 0.0
    return np.add.reduceat(seg, offsets[:-1])


def density(sl, inv_affine, shape):
    if not len(sl):
        return np.zeros(int(np.prod(shape)))
    ijk = np.rint(np.concatenate(sl) @ inv_affine[:3, :3].T + inv_affine[:3, 3]).astype(int)
    ijk = np.clip(ijk, 0, np.array(shape) - 1)
    d = np.bincount(np.ravel_multi_index(ijk.T, shape), minlength=int(np.prod(shape))).astype(float)
    return d / d.sum()


def mdf_shares(a, b, device, n=2000, rng=None, threshold=5.0, block=512):
    import torch
    from dipy.tracking.streamline import set_number_of_points

    if not len(a) or not len(b):
        return np.nan, np.nan
    rng = rng or np.random.default_rng(0)
    pick = lambda s: [s[i] for i in rng.permutation(len(s))[:n]]
    A = torch.as_tensor(np.asarray(set_number_of_points(pick(a), 32)), dtype=torch.float32, device=device)
    B = torch.as_tensor(np.asarray(set_number_of_points(pick(b), 32)), dtype=torch.float32, device=device)
    hit_a = torch.zeros(len(A), dtype=torch.bool, device=device)
    hit_b = torch.zeros(len(B), dtype=torch.bool, device=device)
    Bf = B.flip(1)
    for i in range(0, len(A), block):
        x = A[i:i + block, None]
        d = torch.minimum((x - B[None]).norm(dim=-1).mean(-1), (x - Bf[None]).norm(dim=-1).mean(-1)) < threshold
        hit_a[i:i + block] = d.any(1)
        hit_b |= d.any(0)
    return hit_a.float().mean().item(), hit_b.float().mean().item()


def pair_stats(a, b, seeds_a, seeds_b, inv_affine, shape, device):
    pa, pb = density(a, inv_affine, shape), density(b, inv_affine, shape)
    sa, sb = mdf_shares(a, b, device)
    la, lb = lengths(a), lengths(b)
    return {"yield_a": len(a) / seeds_a, "yield_b": len(b) / seeds_b,
            "yield_rel_diff": abs(len(a) / seeds_a - len(b) / seeds_b) / max(len(a) / seeds_a, len(b) / seeds_b, 1e-9),
            "length_a": la.mean() if len(la) else np.nan, "length_b": lb.mean() if len(lb) else np.nan,
            "length_diff": abs(la.mean() - lb.mean()) if len(la) and len(lb) else np.nan,
            "density_overlap": 2 * np.minimum(pa, pb).sum() / max(pa.sum() + pb.sum(), 1e-12),
            "mdf_share_a": sa, "mdf_share_b": sb}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dwi", type=Path, required=True)
    parser.add_argument("--bonndit-dir", type=Path, required=True)
    parser.add_argument("--mode", default="deepreg", choices=["deepreg", "tom"])
    parser.add_argument("--seeds-per-chunk", type=int, default=1000)
    parser.add_argument("--bundles", nargs="+")
    parser.add_argument("--float64", action="store_true", help="also a GPU float64 port run")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    pre = args.dwi / "preprocessing"
    names = sorted({p.name[1:].split(".chunk")[0] for p in args.bonndit_dir.glob(".*.chunk*.tck")})
    names = [b for b in names if (not args.bundles or b in args.bundles)
             and len(list(args.bonndit_dir.glob(f".{b}.chunk*.tck"))) == 10]
    print(f"{len(names)} bundles with 10 BONNDIT chunks", flush=True)
    rng = np.random.default_rng(0)
    rows = []
    for b in names:
        data = TrackingData.load(pre / "rank-2.nrrd", pre / "odf.nrrd", args.dwi / "tractseg_order8/TOM" / f"{b}.nii.gz",
                                 pre / "wm.nrrd")
        inv, shape = np.linalg.inv(data.affine_vf), data.fodf.shape[:3]
        load = lambda ks: [s for k in ks for s in nib.streamlines.load(args.bonndit_dir / f".{b}.chunk{k:03d}.tck").streamlines]
        half = 5 * args.seeds_per_chunk
        bon = [load(range(5)), load(range(5, 10))]
        mask = args.dwi / "tractseg_order8/bundle_segmentations" / f"{b}.nii.gz"
        port = {}
        for name, dtype in [("port_f32_1", np.float32), ("port_f32_2", np.float32)] + ([("port_f64", np.float64)] if args.float64 else []):
            sl = track(data, seeds_from_mask(mask, half, rng), mode=args.mode, device="cuda", dtype=dtype)
            port[name] = [s for s, L in zip(sl, lengths(sl)) if L >= 40]
        sets = {"bonndit_1": bon[0], "bonndit_2": bon[1], **port}
        pairs = [("bonndit_1", "bonndit_2"), ("port_f32_1", "bonndit_1"), ("port_f32_2", "bonndit_2"), ("port_f32_1", "port_f32_2")]
        if args.float64:
            pairs.append(("port_f64", "bonndit_1"))
        for x, y in pairs:
            rows.append({"bundle": b, "pair": f"{x} vs {y}", **pair_stats(sets[x], sets[y], half, half, inv, shape, "cuda")})
        print(b, " | ".join(f"{r['pair']}: overlap {r['density_overlap']:.3f} mdf {r['mdf_share_a']:.2f}/{r['mdf_share_b']:.2f} "
                            f"yield {r['yield_a']:.3f}/{r['yield_b']:.3f}" for r in rows[-len(pairs):]), flush=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    keys = ["yield_rel_diff", "length_diff", "density_overlap", "mdf_share_a", "mdf_share_b"]
    print(f"\n{'pair':<28}" + "".join(f"{k:>17}" for k in keys) + "   (means over bundles)")
    for pair in dict.fromkeys(r["pair"] for r in rows):
        sel = [r for r in rows if r["pair"] == pair]
        print(f"{pair:<28}" + "".join(f"{np.nanmean([r[k] for r in sel]):>17.3f}" for k in keys))


if __name__ == "__main__":
    main()
