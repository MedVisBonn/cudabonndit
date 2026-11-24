"""Step-level comparison of cudabonndit's DeepReg / TOM / UKF step with BONNDIT (states from record_bonndit_steps.py).

DeepReg is compared with bonndit >= f1fadb5 (record the states with that version).

    PYTHONPATH=src python validation/compare_steps.py steps_TractSeg.npz [--dtype float64 float32] [--device cpu cuda]

Every recorded BONNDIT step is recomputed with the port from the same inputs (point, previous direction, step
index and, for DeepReg, the warm-start low-rank state) and compared: stop decision (info / zero direction),
angle between the next directions, and the low-rank state after the step. Runs in the cudatracking env.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cudabonndit.deepreg import TrackingData, build  # noqa: E402
from cudabonndit.deepreg.kernels import DM, U_BEST, U_MEAN, U_P, U_PROB, UKF_SCRATCH  # noqa: E402
from cudabonndit.deepreg.tracker import params  # noqa: E402


def make_cpu(dtype):
    import numba

    k = build(numba.njit, np.dtype(dtype))
    step_deepreg, step_tom = k["step_deepreg"], k["step_tom"]
    dt = np.dtype(dtype)

    @numba.njit(parallel=True)
    def run(points, olds, restarts, lr_before, fodf, tom, A_vf, mode, mu, info, nxt_out, lr_out):
        for i in numba.prange(points.shape[0]):
            lr = lr_before[i].copy()
            nxt = np.zeros(3, dt)
            q = np.zeros(3, dt)
            y = np.zeros(16, dt)
            tens = np.zeros(15, dt)
            ref = np.zeros(3, dt)
            ten = np.zeros(45, dt)
            der = np.zeros(3, dt)
            testv = np.zeros(3, dt)
            if mode == 0:
                info[i] = step_tom(tom, A_vf, points[i], olds[i], nxt, q, ref)
            else:
                info[i] = step_deepreg(fodf, tom, A_vf, points[i], olds[i], restarts[i], lr, mu, nxt, q, y,
                                       tens, ref, ten, der, testv)
            nxt_out[i] = nxt
            lr_out[i] = lr

    return run


def make_cuda(dtype):
    from numba import cuda, float32, float64

    k = build(cuda.jit(device=True), np.dtype(dtype))
    step_deepreg, step_tom = k["step_deepreg"], k["step_tom"]
    nt = float32 if np.dtype(dtype) == np.float32 else float64

    @cuda.jit
    def run(points, olds, restarts, lr_before, fodf, tom, A_vf, mode, mu, info, nxt_out, lr_out):
        i = cuda.grid(1)
        if i >= points.shape[0]:
            return
        lr = cuda.local.array(12, nt)
        for j in range(12):
            lr[j] = lr_before[i, j]
        nxt = cuda.local.array(3, nt)
        q = cuda.local.array(3, nt)
        y = cuda.local.array(16, nt)
        tens = cuda.local.array(15, nt)
        ref = cuda.local.array(3, nt)
        ten = cuda.local.array(45, nt)
        der = cuda.local.array(3, nt)
        testv = cuda.local.array(3, nt)
        if mode == 0:
            info[i] = step_tom(tom, A_vf, points[i], olds[i], nxt, q, ref)
        else:
            info[i] = step_deepreg(fodf, tom, A_vf, points[i], olds[i], restarts[i], lr, mu, nxt, q, y, tens,
                                   ref, ten, der, testv)
        for j in range(3):
            nxt_out[i, j] = nxt[j]
        for j in range(12):
            lr_out[i, j] = lr[j]

    def call(points, olds, restarts, lr_before, fodf, tom, A_vf, mode, mu, info, nxt_out, lr_out):
        d = [cuda.to_device(a) for a in (points, olds, restarts, lr_before, fodf, tom, A_vf)]
        di, dn, dl = cuda.to_device(info), cuda.to_device(nxt_out), cuda.to_device(lr_out)
        run[(len(points) + 127) // 128, 128](*d, mode, mu, di, dn, dl)
        info[:], nxt_out[:], lr_out[:] = di.copy_to_host(), dn.copy_to_host(), dl.copy_to_host()

    return call


def compare(rec, data, dtype, device):
    dt = np.dtype(dtype)
    fodf, tom, _, _, A_vf, _ = data.cast(dt)
    mode = 1 if str(rec["mode"]) == "TractSeg" else 0
    n = len(rec["info"])
    info = np.zeros(n, np.int32)
    nxt = np.zeros((n, 3), dt)
    lr = np.zeros((n, 12), dt)
    run = make_cpu(dtype) if device == "cpu" else make_cuda(dtype)
    run(rec["point"].astype(dt), rec["old_dir"].astype(dt), rec["restart"].astype(np.int64),
        rec["lr_before"].astype(dt), fodf, tom, A_vf, np.int32(mode), dt.type(float(rec["mu"])),
        info, nxt, lr)
    b_stop = (rec["info"] != 0) | ~rec["next_dir"].any(1)
    p_stop = (info != 0) | ~nxt.any(1)
    both = ~b_stop & ~p_stop
    a, b = rec["next_dir"][both], nxt[both].astype(np.float64)
    cos = np.clip((a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1), -1, 1)
    ang = np.degrees(np.arccos(cos))
    out = {"steps": n, "stop_agreement": float((b_stop == p_stop).mean()),
           "bonndit_stops": int(b_stop.sum()), "port_stops": int(p_stop.sum()),
           "angle_median_deg": float(np.median(ang)) if len(ang) else np.nan,
           "angle_p99_deg": float(np.percentile(ang, 99)) if len(ang) else np.nan,
           "angle_gt_1deg": float((ang > 1).mean()) if len(ang) else np.nan,
           "angle_gt_10deg": float((ang > 10).mean()) if len(ang) else np.nan}
    if mode == 1:
        d = np.abs(lr.astype(np.float64) - rec["lr_after"]).max(1)
        out["lowrank_maxdiff_median"] = float(np.median(d))
        out["lowrank_maxdiff_gt_1e-3"] = float((d > 1e-3).mean())
    return out


def compare_ukf(rec, data, dtype, device):
    """UKF steps: from BONNDIT's state before each step, the port's Kalman update (mean, P after), candidate
    directions and normalised weights, and the chosen direction where one candidate has > 99.9% weight."""
    import numba

    dt = np.dtype(dtype)
    fodf, _, rank, _, A_vf, _ = data.cast(dt)
    R = rank.shape[3]
    d = 4 * R
    if device == "cpu":
        k = build(numba.njit, dt)
        step_ukf = k["step_ukf"]

        @numba.njit(parallel=True)
        def run(points, olds, restarts, halves, m0, P0, fodf, rank, A_vf, prm, info, nxt_out, uk_out):
            for i in numba.prange(points.shape[0]):
                uk = np.zeros(UKF_SCRATCH, dt)
                for a in range(d):
                    uk[U_MEAN + a] = m0[i, a]
                    for b in range(d):
                        uk[U_P + a * DM + b] = P0[i, a, b]
                nxt = np.zeros(3, dt)
                q = np.zeros(3, dt)
                y = np.zeros(16, dt)
                info[i] = step_ukf(fodf, rank, A_vf, points[i], olds[i], restarts[i], R, prm, nxt, q, y, uk,
                                   np.uint64(0), i, halves[i])
                nxt_out[i] = nxt
                uk_out[i] = uk
    else:
        from numba import cuda, float32, float64

        k = build(cuda.jit(device=True), dt)
        step_ukf = k["step_ukf"]
        nt = float32 if dt == np.float32 else float64

        @cuda.jit
        def kern(points, olds, restarts, halves, m0, P0, fodf, rank, A_vf, prm, info, nxt_out, uk_out):
            i = cuda.grid(1)
            if i >= points.shape[0]:
                return
            uk = cuda.local.array(UKF_SCRATCH, nt)
            for a in range(UKF_SCRATCH):
                uk[a] = 0
            for a in range(d):
                uk[U_MEAN + a] = m0[i, a]
                for b in range(d):
                    uk[U_P + a * DM + b] = P0[i, a, b]
            nxt = cuda.local.array(3, nt)
            q = cuda.local.array(3, nt)
            y = cuda.local.array(16, nt)
            info[i] = step_ukf(fodf, rank, A_vf, points[i], olds[i], restarts[i], R, prm, nxt, q, y, uk,
                               np.uint64(0), i, halves[i])
            for j in range(3):
                nxt_out[i, j] = nxt[j]
            for j in range(UKF_SCRATCH):
                uk_out[i, j] = uk[j]

        def run(*a):
            dev = [cuda.to_device(x) for x in a]
            kern[(len(a[0]) + 63) // 64, 64](*dev)
            for x, dx in zip(a[-3:], dev[-3:]):
                x[:] = dx.copy_to_host()

    n = len(rec["info"])
    info = np.zeros(n, np.int32)
    nxt = np.zeros((n, 3), dt)
    uk = np.zeros((n, UKF_SCRATCH), dt)
    run(rec["point"].astype(dt), rec["old_dir"].astype(dt), rec["restart"].astype(np.int64),
        rec["half"].astype(np.int64), rec["mean_before"].astype(dt), rec["P_before"].astype(dt), fodf, rank, A_vf,
        params().astype(dt), info, nxt, uk)
    ok = (rec["info"] == 0) & (info == 0)
    mean = uk[:, U_MEAN:U_MEAN + d].astype(np.float64)
    P = uk[:, U_P:U_P + d * DM].reshape(n, d, DM)[:, :, :d].astype(np.float64)
    mdiff = np.abs(mean - rec["mean_after"])[ok].max(1)
    pdiff = np.abs(P - rec["P_after"])[ok].max((1, 2)) / np.abs(rec["P_after"][ok]).max((1, 2))
    prob = uk[:, U_PROB:U_PROB + 3].astype(np.float64)
    tot = prob.sum(1, keepdims=True)
    prob = np.where(tot > 0, prob / np.where(tot > 0, tot, 1), 0)
    bprob = rec["probability"]
    btot = bprob.sum(1)
    probdiff = np.nan_to_num(np.abs(prob - bprob)[ok].max(1), nan=1.0)
    cand = uk[:, U_BEST:U_BEST + 9].reshape(n, 3, 3).astype(np.float64)
    canddiff = np.abs(cand - rec["test_vectors"])[ok].max((1, 2))
    sure = ok & (bprob.max(1) > 0.999) & rec["next_dir"].any(1) & nxt.any(1)
    sure_port_zero = ok & (bprob.max(1) > 0.999) & rec["next_dir"].any(1) & ~nxt.any(1)
    a, b = rec["next_dir"][sure], nxt[sure].astype(np.float64)
    ang = np.degrees(np.arccos(np.clip((a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1), -1, 1)))
    b_stop = (rec["info"] != 0) | ~rec["next_dir"].any(1)
    p_zero = (info != 0) | (prob.sum(1) == 0)
    b_zero = (rec["info"] != 0) | (btot == 0)
    return {"steps": n, "kalman_info_agreement": float((rec["info"] == info).mean()),
            "mean_maxdiff_median": float(np.median(mdiff)), "mean_maxdiff_p99": float(np.percentile(mdiff, 99)),
            "P_reldiff_median": float(np.median(pdiff)), "P_reldiff_p99": float(np.percentile(pdiff, 99)),
            "weights_maxdiff_p99": float(np.percentile(probdiff, 99)),
            "candidates_maxdiff_p99": float(np.percentile(canddiff, 99)),
            "no_candidate_agreement": float((p_zero == b_zero).mean()),
            "chosen_angle_p99_deg (one candidate > 99.9%)": float(np.percentile(ang, 99)) if len(ang) else np.nan,
            "share_steps_one_candidate": float(sure.mean()), "one_candidate_but_port_none": int(sure_port_zero.sum()),
            "bonndit_stops": int(b_stop.sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("steps", nargs="+", type=Path)
    parser.add_argument("--dtype", nargs="+", default=["float64", "float32"])
    parser.add_argument("--device", nargs="+", default=["cpu"])
    args = parser.parse_args()
    for path in args.steps:
        rec = dict(np.load(path))
        dwi = Path(str(rec["dwi"]))
        ukf = str(rec["mode"]) == "UKF"
        data = TrackingData.load(dwi / "preprocessing/rank-2.nrrd", dwi / "preprocessing/odf.nrrd",
                                 None if ukf else dwi / "tractseg_order8/TOM" / f"{rec['bundle']}.nii.gz",
                                 dwi / "preprocessing/wm.nrrd")
        for device in args.device:
            for dtype in args.dtype:
                res = compare_ukf(rec, data, dtype, device) if ukf else compare(rec, data, dtype, device)
                print(f"{path.name} {device} {dtype}: " + ", ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}"
                                                                  for k, v in res.items()), flush=True)


if __name__ == "__main__":
    main()
