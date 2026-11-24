"""TOM tracking (BONNDIT prob-tracking --interpolation TOM / TractSeg) on CPU (Numba) or GPU (Numba CUDA).

    from cudabonndit.deepreg import TrackingData, track
    data = TrackingData.load(rank2="rank-2.nrrd", fodf="odf.nrrd", tom="AF_left.nii.gz", wm="wm.nrrd")
    seeds = seeds_from_mask("AF_left_mask.nii.gz", 10000, rng)     # world mm, jittered as bonndit
    streamlines = track(data, seeds, mode="deepreg", device="cuda", dtype=np.float32)

Same inputs, parameters and outputs as prob-tracking: rank-2.nrrd (4, rank, X, Y, Z) gives the grid (world ->
index of the fODF, TOM and rank field) and the seed direction (term 0); odf.nrrd (16, X, Y, Z): channel 0
mask, 1..15 the order-4 tensor; the TOM (X, Y, Z, 3) NIfTI is read on that grid (as bonndit, which does
not resample it); wm.nrrd with its own affine (WM density for stopping, > wmmin; index check). Seeds: random
voxels (with replacement) of a mask (> 0.3) plus uniform +-0.5 mm jitter per axis. Streamlines are
assembled as tracking_all: half 0 reversed (without the seed) + half 1, only those with > 5 points, every
sw_save-th point plus the last one.
"""

from dataclasses import dataclass
from functools import lru_cache

import nibabel as nib
import nrrd
import numpy as np

from .kernels import (MODE_DEEPREG, MODE_TOM, MODE_UKF, N_PARAMS, P_KAPPA, P_LAMBDA_MIN, P_MAX_ANGLE, P_MNOISE, P_MU,
                      P_PNOISE, P_SEL_EXP, P_SEL_MAX_ANGLE, P_SEL_SIGMA, P_STEP, P_WMMIN, UKF_SCRATCH,
                      build)

MODES = {"tom": MODE_TOM, "deepreg": MODE_DEEPREG, "ukf": MODE_UKF}


def nrrd_affine(header):
    a = np.eye(4)
    a[:3, :3] = np.asarray(header["space directions"], dtype=np.float64)[-3:, -3:].T
    a[:3, 3] = header["space origin"]
    return a


@dataclass
class TrackingData:
    fodf: np.ndarray     # (X, Y, Z, 16)
    tom: np.ndarray      # (X, Y, Z, 3); zeros (1, 1, 1, 3) without a TOM (mode ukf)
    rank: np.ndarray     # (X, Y, Z, R, 4): lambda, direction of every rank-field term
    wm: np.ndarray       # (Xw, Yw, Zw)
    affine_vf: np.ndarray
    affine_wm: np.ndarray

    @classmethod
    def load(cls, rank2, fodf, tom, wm, check_grid=True):
        """tom: TOM NIfTI, or None (mode ukf)."""
        r, hr = nrrd.read(str(rank2))
        o, _ = nrrd.read(str(fodf))
        w, hw = (nrrd.read(str(wm)) if str(wm).endswith(".nrrd") else (None, None))
        if w is None:
            img = nib.load(str(wm))
            w, affine_wm = img.get_fdata(), img.affine
        else:
            affine_wm = nrrd_affine(hw)
        affine_vf = nrrd_affine(hr)
        if tom is None:
            tom_data = np.zeros((1, 1, 1, 3))
        else:
            t = nib.load(str(tom))
            if check_grid and not np.allclose(t.affine, affine_vf, atol=1e-3):
                raise ValueError(f"TOM {tom} is not on the grid of {rank2} (bonndit reads it in that index space)")
            tom_data = np.asarray(t.dataobj, dtype=np.float64)
        rank = np.moveaxis(r, (0, 1), (-1, -2))            # (4, R, X, Y, Z) -> (X, Y, Z, R, 4)
        return cls(fodf=np.moveaxis(o, 0, -1), tom=tom_data, rank=rank, wm=w,
                   affine_vf=affine_vf, affine_wm=affine_wm)

    def cast(self, dtype):
        c = lambda a: np.ascontiguousarray(a, dtype=dtype)
        return (c(self.fodf), c(self.tom), c(self.rank), c(self.wm), c(np.linalg.inv(self.affine_vf)),
                c(np.linalg.inv(self.affine_wm)))


def seeds_from_mask(mask, n, rng, threshold=0.3):
    """n seeds (world mm) as prob-tracking with a NIfTI / NRRD seed mask: random voxels > threshold (with
    replacement), uniform +-0.5 mm jitter per axis."""
    if str(mask).endswith(".nrrd"):
        data, header = nrrd.read(str(mask))
        affine = nrrd_affine(header)
    else:
        img = nib.load(str(mask))
        data, affine = img.get_fdata(), img.affine
    vox = np.argwhere(data > threshold)
    if not len(vox):
        return np.zeros((0, 3))
    world = vox @ affine[:3, :3].T + affine[:3, 3]
    return world[rng.integers(len(world), size=n)] + rng.uniform(-0.5, 0.5, size=(n, 3))


def params(mu=2.0, wmmin=0.3, step=0.5, max_angle=130.0, mnoise=0.006, kappa=0.03, sel_sigma=1.0, sel_exp=0.0,
           pnoise=(0.005, 0.005, 0.005, 0.1), sel_max_angle=50.0, lambda_min=0.01):
    """Float parameters for the kernels (defaults: prob-tracking's, with the noise of hemitracts' UKF runs, which
    bonndit's fODFModel hard-codes anyway)."""
    prm = np.zeros(N_PARAMS)
    prm[[P_MU, P_WMMIN, P_STEP, P_MAX_ANGLE, P_MNOISE, P_KAPPA, P_SEL_SIGMA, P_SEL_EXP, P_SEL_MAX_ANGLE, P_LAMBDA_MIN]] = (
        mu, wmmin, step, max_angle, mnoise, kappa, sel_sigma, sel_exp, sel_max_angle, lambda_min)
    prm[P_PNOISE:P_PNOISE + 4] = pnoise
    return prm


@lru_cache(maxsize=None)
def cpu_runner(dtype_name, uk_size):
    import numba

    k = build(numba.njit, np.dtype(dtype_name))
    track_seed = k["track_seed"]
    dt = np.dtype(dtype_name)

    @numba.njit(parallel=True)
    def run(seeds, out, counts, fodf, tom, rank, wm, A_vf, A_wm, mode, R, rng_seed, prm, s0):
        for s in numba.prange(seeds.shape[0]):
            lr = np.zeros(12, dt)
            old = np.zeros(3, dt)
            nxt = np.zeros(3, dt)
            q = np.zeros(3, dt)
            y = np.zeros(16, dt)
            tens = np.zeros(15, dt)
            ref = np.zeros(3, dt)
            ten = np.zeros(45, dt)
            der = np.zeros(3, dt)
            testv = np.zeros(3, dt)
            init = np.zeros(3, dt)
            uk = np.zeros(uk_size, dt)
            track_seed(s, s + s0, seeds, out, counts, fodf, tom, rank, wm, A_vf, A_wm, mode, R, rng_seed, prm,
                       lr, old, nxt, q, y, tens, ref, ten, der, testv, init, uk)

    return run, k


@lru_cache(maxsize=None)
def gpu_runner(dtype_name, uk_size):
    from numba import cuda, float32, float64

    k = build(cuda.jit(device=True), np.dtype(dtype_name))
    track_seed = k["track_seed"]
    nt = float32 if dtype_name == "float32" else float64

    @cuda.jit
    def run(seeds, out, counts, fodf, tom, rank, wm, A_vf, A_wm, mode, R, rng_seed, prm, s0):
        s = cuda.grid(1)
        if s >= seeds.shape[0]:
            return
        lr = cuda.local.array(12, nt)
        old = cuda.local.array(3, nt)
        nxt = cuda.local.array(3, nt)
        q = cuda.local.array(3, nt)
        y = cuda.local.array(16, nt)
        tens = cuda.local.array(15, nt)
        ref = cuda.local.array(3, nt)
        ten = cuda.local.array(45, nt)
        der = cuda.local.array(3, nt)
        testv = cuda.local.array(3, nt)
        init = cuda.local.array(3, nt)
        uk = cuda.local.array(uk_size, nt)
        track_seed(s, s + s0, seeds, out, counts, fodf, tom, rank, wm, A_vf, A_wm, mode, R, rng_seed, prm,
                   lr, old, nxt, q, y, tens, ref, ten, der, testv, init, uk)

    return run, k


def track_halves(data, seeds, mode="deepreg", device="cpu", dtype=np.float32, max_steps=300,
                 rng_seed=0, batch=100_000, threads=128, **param_kwargs):
    """Both halves of every seed: (paths (n, 2, max_steps, 3), counts (n, 2)) in world mm. param_kwargs: params()."""
    dt = np.dtype(dtype)
    arrays = data.cast(dt)
    R = int(data.rank.shape[3])
    if mode == "ukf" and R > 3:
        raise ValueError("ukf supports rank <= 3")
    seeds = np.ascontiguousarray(seeds, dtype=dt)
    paths = np.zeros((len(seeds), 2, max_steps, 3), dt)
    counts = np.zeros((len(seeds), 2), np.int32)
    prm = params(**param_kwargs).astype(dt)
    uk_size = UKF_SCRATCH if mode == "ukf" else 1
    scalars = (np.int32(MODES[mode]), np.int32(R), np.uint64(rng_seed))
    if device == "cpu":
        run, _ = cpu_runner(dt.name, uk_size)
        run(seeds, paths, counts, *arrays, *scalars, prm, np.int64(0))
        return paths, counts
    from numba import cuda

    run, _ = gpu_runner(dt.name, uk_size)
    dev = [cuda.to_device(a) for a in arrays]
    d_prm = cuda.to_device(prm)
    for start in range(0, len(seeds), batch):
        part = seeds[start:start + batch]
        d_seeds = cuda.to_device(part)
        d_out = cuda.device_array((len(part), 2, max_steps, 3), dt)
        d_counts = cuda.device_array((len(part), 2), np.int32)
        blocks = (len(part) + threads - 1) // threads
        # random draws use the global streamline index (start + s): identical to the CPU for any batch size
        run[blocks, threads](d_seeds, d_out, d_counts, *dev, *scalars, d_prm, np.int64(start))
        paths[start:start + len(part)] = d_out.copy_to_host()
        counts[start:start + len(part)] = d_counts.copy_to_host()
    return paths, counts


def assemble(paths, counts, sw_save=2, min_points=6):
    """Streamlines as tracking_all: half 0 reversed without the seed, then half 1; > 5 points; every sw_save-th
    point plus the last. Returns a list of (m, 3) float arrays (vectorized gather, no per-streamline loop
    over points)."""
    n0, n1 = counts[:, 0].astype(np.int64), counts[:, 1].astype(np.int64)
    first = np.maximum(n0 - 1, 0)                     # half 0 without its seed
    total = first + n1
    keep = np.flatnonzero(total >= min_points)
    if not len(keep):
        return []
    first, n1, total = first[keep], n1[keep], total[keep]
    offsets = np.r_[0, np.cumsum(total)]
    pos = np.arange(offsets[-1]) - np.repeat(offsets[:-1], total)          # position within its streamline
    sl = np.repeat(np.arange(len(keep)), total)
    in_first = pos < first[sl]
    half = np.where(in_first, 0, 1)
    idx = np.where(in_first, first[sl] - pos, pos - first[sl])            # half 0: n0-1 .. 1, half 1: 0 .. n1-1
    points = paths[keep[sl], half, idx]
    # subsample: every sw_save-th point + the last (bonndit appends the last point even if already included)
    take = (pos % sw_save == 0)
    last = pos == total[sl] - 1
    sel_pts = np.concatenate([points[take], points[last]])
    sel_sl = np.concatenate([sl[take], sl[last]])
    sel_pos = np.concatenate([pos[take], pos[last] + 0.5])                # the appended last point after all
    order = np.lexsort((sel_pos, sel_sl))
    sel_pts, sel_sl = sel_pts[order], sel_sl[order]
    bounds = np.r_[0, np.cumsum(np.bincount(sel_sl, minlength=len(keep)))]
    return np.split(sel_pts.astype(np.float32), bounds[1:-1])


def track(data, seeds, sw_save=2, **kwargs):
    paths, counts = track_halves(data, seeds, **kwargs)
    return assemble(paths, counts, sw_save=sw_save)


def save_tck(streamlines, path, affine=None):
    tractogram = nib.streamlines.Tractogram(streamlines, affine_to_rasmm=np.eye(4))
    nib.streamlines.save(tractogram, str(path))
