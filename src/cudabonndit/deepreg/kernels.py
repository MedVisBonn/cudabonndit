"""Per-streamline TOM tracking of BONNDIT's prob-tracking, as Numba functions for CPU (njit) and GPU (cuda.jit).

Two direction rules (bonndit.tracking.interpolation):
    MODE_TOM      TomReg: follow the TOM (sign-ambiguous trilinear interpolation, bonndit trilinear_v_amb)
    MODE_DEEPREG  DeepReg (Gruen et al. 2025, "TOM-regularized"): rank-3 low-rank approximation of the
                  order-4 fODF, refitted at every step (warm start) with a penalty mu towards the TOM
                  (bonndit.directions.regLowRank.RegLowRank.optimize_tensor); follow the term closest to the
                  TOM, stop if it is > 60 deg from the TOM or the previous step; where the TOM is zero,
                  follow the term closest to the previous step (TractSegGetter, stop beyond cos 0.7).
    MODE_UKF      UKFFodf (prob-tracking --ukf LowRank, -prob Gaussian): unscented Kalman filter on a rank-R
                  low-rank model of the order-4 fODF (state per tensor: unit direction, lambda; bonndit
                  Kalman / fODFModel, kappa 0.03), candidates direction * lambda^0.25 (lambda > 0.1), one drawn
                  with weights exp(-1/2 ((angle - exp) / sigma)^2) for angles < 50 deg (Gaussian selector;
                  C rand() replaced by a counter-based hash of seed / streamline / half / step)
and the tracking loop of bonndit.tracking.tracking_prob (forward_tracking, both halves from the seed, Euler
steps, WM / index / curvature stopping, seed direction from the rank-2 field as Interpolation.main_dir).

Everything is written once with explicit offsets and scratch arrays passed in, and compiled by build() for a
target (njit or cuda device functions) and a float dtype (float32 for speed, float64 to check the port
against bonndit).

The regularized fit follows bonndit's RegLowRank.optimize_tensor (bonndit master >= f1fadb5); validated step
by step against it (validation/: identical in float64).
"""

import math

import numpy as np

from .candidates import CANDIDATES

MODE_TOM, MODE_DEEPREG, MODE_UKF = 0, 1, 2

# float parameters (prm array): index of each
P_MU, P_WMMIN, P_STEP, P_MAX_ANGLE, P_MNOISE, P_KAPPA, P_SEL_SIGMA, P_SEL_EXP = 0, 1, 2, 3, 4, 5, 6, 7
P_PNOISE = 8                     # 8..11: process noise diagonal, repeated per tensor
P_SEL_MAX_ANGLE, P_LAMBDA_MIN = 12, 13
N_PARAMS = 14

# UKF scratch (one array per streamline): state <= 12 (rank <= 3), <= 25 sigma points, 15 observations (order 4)
DM, NSM = 12, 25
U_MEAN, U_P, U_L, U_X, U_X2, U_XM = 0, 12, 156, 300, 600, 900
U_G, U_G2, U_YM, U_PXX, U_PXY, U_PYY = 912, 1287, 1662, 1677, 1821, 2001
U_PINV, U_K, U_OBS, U_T15, U_BEST, U_PROB = 2226, 2451, 2631, 2646, 2661, 2670
UKF_SCRATCH = 2673

# results of one step (bonndit: interpolate() return value and next_dir)
STEP_OK, STEP_STOP_KEEP = 0, 1   # STEP_STOP_KEEP: interpolate() != 0 -> stop, current point kept


def build(jit, dtype):
    """Namespace of the compiled functions for `jit` (numba.njit or a cuda device-function decorator)."""
    f = np.dtype(dtype).type
    Z, ONE, TWO, THREE, FOUR, SIX, TWELVE = f(0), f(1), f(2), f(3), f(4), f(6), f(12)
    FIFTH, HALF, TENTH, QUARTER = f(0.2), f(0.5), f(0.1), f(0.25)
    BETA, GAMMA, SIGMA = f(0.3), f(0.9), f(0.5)                     # TijkRefineRank1Parm
    EPS_START, EPS_IMPR1, EPS_RES, EPS_IMPR = f(1e-10), f(1e-6), f(1e-10), f(1e-4)
    COS_TRACTSEG = f(0.7)
    RAD2DEG = f(180.0 / math.pi)
    MAX_TRY = 200
    CAND = CANDIDATES.astype(dtype)
    P0 = f(0.01)                                                   # fODFModel.kinit: P = 0.01 I
    GOLD, MIX1, MIX2 = np.uint64(0x9E3779B97F4A7C15), np.uint64(0xBF58476D1CE4E5B9), np.uint64(0x94D049BB133111EB)
    SH11, SH27, SH30, SH31 = np.uint64(11), np.uint64(27), np.uint64(30), np.uint64(31)
    TWO_M53 = f(2.0 ** -53)
    EXP_UNDERFLOW_F64 = f(745.1332191019411)                    # exp(-x) == 0.0 in double beyond this

    # ------------------------------------------------------------------ order-4 tensors (bonndit.utilc.hota)

    @jit
    def s_form(a, x, y, z):
        v00, v01, v02, v11, v12, v22 = x * x, x * y, x * z, y * y, y * z, z * z
        return (a[0] * v00 * v00 + FOUR * a[1] * v00 * v01 + FOUR * a[2] * v00 * v02 + SIX * a[3] * v00 * v11
                + TWELVE * a[4] * v00 * v12 + SIX * a[5] * v00 * v22 + FOUR * a[6] * v01 * v11
                + TWELVE * a[7] * v01 * v12 + TWELVE * a[8] * v01 * v22 + FOUR * a[9] * v02 * v22
                + a[10] * v11 * v11 + FOUR * a[11] * v11 * v12 + SIX * a[12] * v11 * v22
                + FOUR * a[13] * v12 * v22 + a[14] * v22 * v22)

    @jit
    def v_form(a, x, y, z, out):
        v000, v001, v002, v011, v012 = x * x * x, x * x * y, x * x * z, x * y * y, x * y * z
        v022, v111, v112, v122, v222 = x * z * z, y * y * y, y * y * z, y * z * z, z * z * z
        out[0] = (a[0] * v000 + a[6] * v111 + a[9] * v222 + SIX * a[4] * v012
                  + THREE * (a[1] * v001 + a[2] * v002 + a[3] * v011 + a[5] * v022 + a[7] * v112 + a[8] * v122))
        out[1] = (a[1] * v000 + a[10] * v111 + a[13] * v222 + SIX * a[7] * v012
                  + THREE * (a[3] * v001 + a[4] * v002 + a[6] * v011 + a[8] * v022 + a[11] * v112 + a[12] * v122))
        out[2] = (a[2] * v000 + a[11] * v111 + a[14] * v222 + SIX * a[8] * v012
                  + THREE * (a[4] * v001 + a[5] * v002 + a[7] * v011 + a[9] * v022 + a[12] * v112 + a[13] * v122))

    @jit
    def sym_eval(out, o, s, x, y, z):
        """out[o:o+15] = s * v^(x4) (hota_4o3d_sym_eval)."""
        v00, v01, v02, v11, v12, v22 = x * x, x * y, x * z, y * y, y * z, z * z
        out[o + 0] = s * v00 * v00
        out[o + 1] = s * v00 * v01
        out[o + 2] = s * v00 * v02
        out[o + 3] = s * v00 * v11
        out[o + 4] = s * v00 * v12
        out[o + 5] = s * v00 * v22
        out[o + 6] = s * v01 * v11
        out[o + 7] = s * v01 * v12
        out[o + 8] = s * v01 * v22
        out[o + 9] = s * v02 * v22
        out[o + 10] = s * v11 * v11
        out[o + 11] = s * v11 * v12
        out[o + 12] = s * v11 * v22
        out[o + 13] = s * v12 * v22
        out[o + 14] = s * v22 * v22

    @jit
    def sym_norm(a):
        t = (a[0] * a[0] + a[10] * a[10] + a[14] * a[14]
             + FOUR * (a[1] * a[1] + a[2] * a[2] + a[6] * a[6] + a[9] * a[9] + a[11] * a[11] + a[13] * a[13])
             + SIX * (a[3] * a[3] + a[5] * a[5] + a[12] * a[12])
             + TWELVE * (a[4] * a[4] + a[7] * a[7] + a[8] * a[8]))
        return math.sqrt(t)

    @jit
    def init_max(tens, lr, o):
        """bonndit.utilc.lowrank.init_max_3d: best of the 30 candidates -> lr[o] = value, lr[o+1:o+4] = dir."""
        best = s_form(tens, CAND[0, 0], CAND[0, 1], CAND[0, 2])
        bi = 0
        for i in range(1, 30):
            val = s_form(tens, CAND[i, 0], CAND[i, 1], CAND[i, 2])
            if val > best:
                best = val
                bi = i
        lr[o] = best
        lr[o + 1] = CAND[bi, 0]
        lr[o + 2] = CAND[bi, 1]
        lr[o + 3] = CAND[bi, 2]

    # ------------------------------------------------------------------ regularized low-rank (RegLowRank)

    @jit
    def grad(der, reg, tens, lr, o, ref, mu):
        """Projected gradient on the sphere of lambda * s(v) (+ mu |v . ref| for the regularized term)."""
        lam, x, y, z = lr[o], lr[o + 1], lr[o + 2], lr[o + 3]
        v_form(tens, x, y, z, der)
        der[0] *= FOUR * lam
        der[1] *= FOUR * lam
        der[2] *= FOUR * lam
        if reg:
            # derivative of mu |v . ref|: sign(v . ref) mu ref
            sgn = ONE if x * ref[0] + y * ref[1] + z * ref[2] > Z else -ONE
            der[0] += sgn * mu * ref[0]
            der[1] += sgn * mu * ref[1]
            der[2] += sgn * mu * ref[2]
        scale = der[0] * x + der[1] * y + der[2] * z
        der[0] -= scale * x
        der[1] -= scale * y
        der[2] -= scale * z

    @jit
    def reg_value(tens, x, y, z, ref, mu):
        s = s_form(tens, x, y, z)
        return s * s + TWO * mu * abs(x * ref[0] + y * ref[1] + z * ref[2])

    @jit
    def minimize_single_peak(lr, o, tens, ref, reg, mu, der, testv):
        """RegLowRank.minimize_single_peak: projected gradient ascent with Armijo steps on lr[o:o+4]; the
        regularized term maximises s^2 + 2 mu |v . ref|."""
        sign = ONE if (reg or lr[o] > Z) else -ONE
        anisonorm = sym_norm(tens)
        if anisonorm < EPS_START:
            return 1
        alpha = BETA / anisonorm
        beta = alpha
        if reg:
            oldval = lr[o] * lr[o] + TWO * mu * abs(lr[o + 1] * ref[0] + lr[o + 2] * ref[1] + lr[o + 3] * ref[2])
        else:
            oldval = lr[o]
        grad(der, reg, tens, lr, o, ref, mu)
        val = oldval
        while True:
            armijoct = 0
            while True:
                armijoct += 1
                der_len = math.sqrt(der[0] * der[0] + der[1] * der[1] + der[2] * der[2])
                if armijoct > MAX_TRY:
                    return 2
                testv[0] = lr[o + 1] + sign * alpha * der[0]
                testv[1] = lr[o + 2] + sign * alpha * der[1]
                testv[2] = lr[o + 3] + sign * alpha * der[2]
                nrm = math.sqrt(testv[0] * testv[0] + testv[1] * testv[1] + testv[2] * testv[2])
                testv[0] /= nrm
                testv[1] /= nrm
                testv[2] /= nrm
                d = lr[o + 1] * testv[0] + lr[o + 2] * testv[1] + lr[o + 3] * testv[2]
                dist = ONE - d * d
                if reg:
                    val = reg_value(tens, testv[0], testv[1], testv[2], ref, mu)
                else:
                    val = s_form(tens, testv[0], testv[1], testv[2])
                if sign * val >= sign * oldval + SIGMA * der_len * dist:
                    lr[o + 1] = testv[0]
                    lr[o + 2] = testv[1]
                    lr[o + 3] = testv[2]
                    lr[o] = s_form(tens, testv[0], testv[1], testv[2])
                    grad(der, reg, tens, lr, o, ref, mu)
                    if alpha < beta:
                        alpha /= GAMMA
                    break
                alpha *= GAMMA
            if sign * (val - oldval) <= EPS_IMPR1 * anisonorm:
                break
            oldval = val
        return 1

    @jit
    def min_mapping(lr, ref):
        index = 0
        v_max = Z
        for i in range(3):
            if lr[4 * i] >= Z:
                v = abs(lr[4 * i + 1] * ref[0] + lr[4 * i + 2] * ref[1] + lr[4 * i + 3] * ref[2])
                if v > v_max:
                    index = i
                    v_max = v
        return index

    @jit
    def ref_term(lr, index, ref, mu):
        return mu * (ONE - abs(lr[4 * index + 1] * ref[0] + lr[4 * index + 2] * ref[1] + lr[4 * index + 3] * ref[2]))

    @jit
    def optimize_tensor(tens, lr, index, ref, mu, ten, der, testv):
        """RegLowRank.optimize_tensor: rank-3 refinement of lr (warm start) on tens (modified: residual)."""
        orig_norm = np.float32(sym_norm(tens))  # bonndit: cdef float
        for i in range(3):
            sym_eval(ten, 15 * i, lr[4 * i], lr[4 * i + 1], lr[4 * i + 2], lr[4 * i + 3])
            for j in range(15):
                tens[j] -= ten[15 * i + j]
        k = 0
        counter = 0
        while k < 100:
            k += 1
            changed = 0
            res_norm = sym_norm(tens) + ref_term(lr, index, ref, mu)
            if ref[0] * ref[0] + ref[1] * ref[1] + ref[2] * ref[2] > Z:
                new_idx = min_mapping(lr, ref)
                if new_idx != index:
                    index = new_idx
                    changed = 1
                    counter += 1
            for i in range(3):
                o = 4 * i
                if lr[o] == Z:
                    init_max(tens, lr, o)
                else:
                    for j in range(15):
                        tens[j] += ten[15 * i + j]
                    lr[o] = s_form(tens, lr[o + 1], lr[o + 2], lr[o + 3])
                minimize_single_peak(lr, o, tens, ref, index == i and mu > Z, mu, der, testv)
                if lr[o] > Z:
                    sym_eval(ten, 15 * i, lr[o], lr[o + 1], lr[o + 2], lr[o + 3])
                    for j in range(15):
                        tens[j] -= ten[15 * i + j]
                elif index == i and mu > Z:
                    lr[o] = Z
                else:
                    lr[o] = Z
                    lr[o + 1] = Z
                    lr[o + 2] = Z
                    lr[o + 3] = Z
            new_norm = sym_norm(tens) + ref_term(lr, index, ref, mu)
            if counter > 10:
                break
            if changed == 0 and (new_norm <= EPS_RES or abs(res_norm - new_norm) < EPS_IMPR * orig_norm):
                break
        return index

    # ------------------------------------------------------------------ interpolation (bonndit.utilc.trilinear)

    @jit
    def to_index(A, p, out):
        for r in range(3):
            out[r] = A[r, 0] * p[0] + A[r, 1] * p[1] + A[r, 2] * p[2] + A[r, 3]

    @jit
    def corner(data, i, j, k, c):
        if i < 0 or j < 0 or k < 0 or i >= data.shape[0] or j >= data.shape[1] or k >= data.shape[2]:
            return Z
        return data[i, j, k, c]

    @jit
    def trilinear(data, q, out, n, amb):
        """out[:n] = trilinear interpolation of data[..., :n] at index q; amb: sign-align the 8 corner vectors
        (first 3 channels) to the first non-zero corner, as trilinear_v_amb."""
        i0, j0, k0 = int(q[0]), int(q[1]), int(q[2])
        fx, fy, fz = q[0] - f(math.floor(q[0])), q[1] - f(math.floor(q[1])), q[2] - f(math.floor(q[2]))
        for c in range(n):
            out[c] = Z
        bx = Z
        by = Z
        bz = Z
        have = False
        for corner_i in range(8):
            di, dj, dk = corner_i % 2, (corner_i // 2) % 2, (corner_i // 4) % 2
            w = ((fx if di else ONE - fx) * (fy if dj else ONE - fy) * (fz if dk else ONE - fz))
            sgn = ONE
            if amb:
                cx = corner(data, i0 + di, j0 + dj, k0 + dk, 0)
                cy = corner(data, i0 + di, j0 + dj, k0 + dk, 1)
                cz = corner(data, i0 + di, j0 + dj, k0 + dk, 2)
                if have:
                    if cx * bx + cy * by + cz * bz < Z:
                        sgn = -ONE
                elif cx * cx + cy * cy + cz * cz != Z:
                    bx, by, bz = cx, cy, cz
                    have = True
            for c in range(n):
                out[c] += w * sgn * corner(data, i0 + di, j0 + dj, k0 + dk, c)

    @jit
    def linear(vol, q):
        i0, j0, k0 = int(q[0]), int(q[1]), int(q[2])
        fx, fy, fz = q[0] - f(math.floor(q[0])), q[1] - f(math.floor(q[1])), q[2] - f(math.floor(q[2]))
        acc = Z
        for corner_i in range(8):
            di, dj, dk = corner_i % 2, (corner_i // 2) % 2, (corner_i // 4) % 2
            i, j, k = i0 + di, j0 + dj, k0 + dk
            if i < vol.shape[0] and j < vol.shape[1] and k < vol.shape[2]:
                w = (fx if di else ONE - fx) * (fy if dj else ONE - fy) * (fz if dk else ONE - fz)
                acc += w * vol[i, j, k]
        return acc

    # ------------------------------------------------------------------ one step (interpolate())

    @jit
    def step_tom(tom, A_vf, point, old, nxt, q, ref):
        to_index(A_vf, point, q)
        trilinear(tom, q, ref, 3, True)
        s = math.sqrt(ref[0] * ref[0] + ref[1] * ref[1] + ref[2] * ref[2])
        if s == Z:
            return STEP_STOP_KEEP
        sgn = -ONE if (ref[0] * old[0] + ref[1] * old[1] + ref[2] * old[2]) / s < Z else ONE
        nxt[0] = sgn * ref[0] / s
        nxt[1] = sgn * ref[1] / s
        nxt[2] = sgn * ref[2] / s
        return STEP_OK

    @jit
    def step_deepreg(fodf, tom, A_vf, point, old, restart, lr, mu, nxt, q, y, tens, ref, ten, der, testv):
        if restart == 0:
            for i in range(12):
                lr[i] = Z
        to_index(A_vf, point, q)
        trilinear(fodf, q, y, 16, False)
        trilinear(tom, q, ref, 3, True)
        s = math.sqrt(ref[0] * ref[0] + ref[1] * ref[1] + ref[2] * ref[2])
        if s != Z:
            ref[0] /= s
            ref[1] /= s
            ref[2] /= s
        for j in range(15):
            tens[j] = y[j + 1]
        optimize_tensor(tens, lr, 0, ref, Z, ten, der, testv)
        nxt[0] = Z
        nxt[1] = Z
        nxt[2] = Z
        if y[0] == Z:
            return -1
        has_ref = ref[0] * ref[0] + ref[1] * ref[1] + ref[2] * ref[2] > Z
        idx = 0
        if has_ref and mu > Z:
            for j in range(15):
                tens[j] = y[j + 1]
            idx = min_mapping(lr, ref)
            idx = optimize_tensor(tens, lr, idx, ref, mu, ten, der, testv)
        if has_ref:
            min_ang = Z
            for i in range(3):
                if lr[4 * i] < TENTH:
                    continue
                a = abs(ref[0] * lr[4 * i + 1] + ref[1] * lr[4 * i + 2] + ref[2] * lr[4 * i + 3])
                if a > min_ang:
                    min_ang = a
                    idx = i
            a_old = abs(old[0] * lr[4 * idx + 1] + old[1] * lr[4 * idx + 2] + old[2] * lr[4 * idx + 3])
            if min_ang < HALF or a_old < HALF:
                return STEP_OK                     # next_dir = 0: stop (bonndit returns 0, next_point_checker stops)
            nxt[0] = lr[4 * idx + 1]
            nxt[1] = lr[4 * idx + 2]
            nxt[2] = lr[4 * idx + 3]
            if nxt[0] * old[0] + nxt[1] * old[1] + nxt[2] * old[2] < Z:
                nxt[0] = -nxt[0]
                nxt[1] = -nxt[1]
                nxt[2] = -nxt[2]
        else:
            for i in range(3):
                if lr[4 * i] < TENTH:
                    lr[4 * i] = Z
                    lr[4 * i + 1] = Z
                    lr[4 * i + 2] = Z
                    lr[4 * i + 3] = Z
            best = 0
            min_v = Z
            for i in range(3):
                if lr[4 * i] == Z:
                    continue
                v = abs(lr[4 * i + 1] * old[0] + lr[4 * i + 2] * old[1] + lr[4 * i + 3] * old[2])
                if v > min_v:
                    best = i
                    min_v = v
            if min_v >= COS_TRACTSEG:
                nxt[0] = lr[4 * best + 1]
                nxt[1] = lr[4 * best + 2]
                nxt[2] = lr[4 * best + 3]
                if old[0] * nxt[0] + old[1] * nxt[1] + old[2] * nxt[2] < Z:
                    nxt[0] = -nxt[0]
                    nxt[1] = -nxt[1]
                    nxt[2] = -nxt[2]
        return STEP_OK

    # ------------------------------------------------------------------ UKF LowRank (UKFFodf, Kalman, fODFModel)

    @jit
    def rand_uniform(rng_seed, s, half, k):
        """Counter-based uniform [0, 1) (splitmix64 of seed, streamline, half, step): replaces C rand()."""
        x = np.uint64(rng_seed) ^ (np.uint64(s) * GOLD) ^ (np.uint64(half * 1048576 + k) * MIX1)
        x ^= x >> SH30
        x *= MIX1
        x ^= x >> SH27
        x *= MIX2
        x ^= x >> SH31
        return f(x >> SH11) * TWO_M53

    @jit
    def ukf_kinit(rank, q, R, uk):
        """fODFModel.kinit: state from the rank field at the voxel int(index) (truncation), P = 0.01 I."""
        i0, j0, k0 = int(q[0]), int(q[1]), int(q[2])
        i0, j0, k0 = min(i0, rank.shape[0] - 1), min(j0, rank.shape[1] - 1), min(k0, rank.shape[2] - 1)
        d = 4 * R
        for i in range(R):
            uk[U_MEAN + 4 * i + 0] = rank[i0, j0, k0, i, 1]
            uk[U_MEAN + 4 * i + 1] = rank[i0, j0, k0, i, 2]
            uk[U_MEAN + 4 * i + 2] = rank[i0, j0, k0, i, 3]
            uk[U_MEAN + 4 * i + 3] = rank[i0, j0, k0, i, 0]
        for a in range(d):
            for b in range(d):
                uk[U_P + a * DM + b] = P0 if a == b else Z

    @jit
    def ukf_update(uk, R, prm):
        """Kalman.update_kalman_parameters with fODFModel; observation uk[U_OBS:+15]. Returns dpotrf's info."""
        d = 4 * R
        ns = 2 * d + 1
        kappa, lam_min = prm[5], prm[13]
        c = f(d) + kappa
        w0, wi = kappa / c, ONE / (TWO * c)
        sc = math.sqrt(c)
        # Cholesky P = L L^T (lower), sigma points mean +- columns of sqrt(d + kappa) L
        for a in range(d):
            for b in range(d):
                uk[U_L + a * DM + b] = Z
        for j in range(d):
            s = uk[U_P + j * DM + j]
            for m in range(j):
                s -= uk[U_L + j * DM + m] * uk[U_L + j * DM + m]
            if not s > Z:
                return j + 1
            ljj = math.sqrt(s)
            uk[U_L + j * DM + j] = ljj
            for i in range(j + 1, d):
                t = uk[U_P + i * DM + j]
                for m in range(j):
                    t -= uk[U_L + i * DM + m] * uk[U_L + j * DM + m]
                uk[U_L + i * DM + j] = t / ljj
        for a in range(d):
            m = uk[U_MEAN + a]
            uk[U_X + a * NSM] = m
            for k in range(d):
                v = sc * uk[U_L + a * DM + k]
                uk[U_X + a * NSM + 1 + k] = m + v
                uk[U_X + a * NSM + 1 + d + k] = m - v
        # constrain: unit directions (if non-zero), lambda >= lambda_min
        for j in range(ns):
            for i in range(R):
                b = U_X + (4 * i) * NSM + j
                x, y, z = uk[b], uk[b + NSM], uk[b + 2 * NSM]
                n = math.sqrt(x * x + y * y + z * z)
                if n != Z:
                    uk[b], uk[b + NSM], uk[b + 2 * NSM] = x / n, y / n, z / n
                uk[b + 3 * NSM] = max(uk[b + 3 * NSM], lam_min)
        # predicted state mean and deviations
        for a in range(d):
            acc = w0 * uk[U_X + a * NSM]
            for j in range(1, ns):
                acc += wi * uk[U_X + a * NSM + j]
            uk[U_XM + a] = acc
            for j in range(ns):
                uk[U_X2 + a * NSM + j] = uk[U_X + a * NSM + j] - acc
        # predicted observations: sum over tensors of lambda v^(x4)
        for j in range(ns):
            for l in range(15):
                uk[U_G + l * NSM + j] = Z
            for i in range(R):
                b = U_X + (4 * i) * NSM + j
                lam = max(uk[b + 3 * NSM], f(0.01))
                sym_eval(uk, U_T15, lam, uk[b], uk[b + NSM], uk[b + 2 * NSM])
                for l in range(15):
                    uk[U_G + l * NSM + j] += uk[U_T15 + l]
        for l in range(15):
            acc = w0 * uk[U_G + l * NSM]
            for j in range(1, ns):
                acc += wi * uk[U_G + l * NSM + j]
            uk[U_YM + l] = acc
            for j in range(ns):
                uk[U_G2 + l * NSM + j] = uk[U_G + l * NSM + j] - acc
        # covariances
        for a in range(d):
            for b in range(d):
                acc = w0 * uk[U_X2 + a * NSM] * uk[U_X2 + b * NSM]
                for j in range(1, ns):
                    acc += wi * uk[U_X2 + a * NSM + j] * uk[U_X2 + b * NSM + j]
                if a == b:
                    acc += prm[8 + a % 4]
                uk[U_PXX + a * DM + b] = acc
            for l in range(15):
                acc = w0 * uk[U_X2 + a * NSM] * uk[U_G2 + l * NSM]
                for j in range(1, ns):
                    acc += wi * uk[U_X2 + a * NSM + j] * uk[U_G2 + l * NSM + j]
                uk[U_PXY + a * 15 + l] = acc
        for l in range(15):
            for m in range(15):
                acc = w0 * uk[U_G2 + l * NSM] * uk[U_G2 + m * NSM]
                for j in range(1, ns):
                    acc += wi * uk[U_G2 + l * NSM + j] * uk[U_G2 + m * NSM + j]
                if l == m:
                    acc += prm[4]
                uk[U_PYY + l * 15 + m] = acc
        # inverse of P_yy (Gauss-Jordan, partial pivoting; bonndit: LAPACK dgetrf / dgetri)
        for l in range(15):
            for m in range(15):
                uk[U_PINV + l * 15 + m] = ONE if l == m else Z
        for col in range(15):
            piv = col
            best = abs(uk[U_PYY + col * 15 + col])
            for r in range(col + 1, 15):
                v = abs(uk[U_PYY + r * 15 + col])
                if v > best:
                    best = v
                    piv = r
            if piv != col:
                for m in range(15):
                    t = uk[U_PYY + col * 15 + m]
                    uk[U_PYY + col * 15 + m] = uk[U_PYY + piv * 15 + m]
                    uk[U_PYY + piv * 15 + m] = t
                    t = uk[U_PINV + col * 15 + m]
                    uk[U_PINV + col * 15 + m] = uk[U_PINV + piv * 15 + m]
                    uk[U_PINV + piv * 15 + m] = t
            dinv = ONE / uk[U_PYY + col * 15 + col]
            for m in range(15):
                uk[U_PYY + col * 15 + m] *= dinv
                uk[U_PINV + col * 15 + m] *= dinv
            for r in range(15):
                if r != col:
                    fct = uk[U_PYY + r * 15 + col]
                    if fct != Z:
                        for m in range(15):
                            uk[U_PYY + r * 15 + m] -= fct * uk[U_PYY + col * 15 + m]
                            uk[U_PINV + r * 15 + m] -= fct * uk[U_PINV + col * 15 + m]
        # gain K = P_xy P_yy^-1, mean = x_mean + K (y - y_mean), P = P_xx - P_xy K^T
        for a in range(d):
            for m in range(15):
                acc = Z
                for l in range(15):
                    acc += uk[U_PXY + a * 15 + l] * uk[U_PINV + l * 15 + m]
                uk[U_K + a * 15 + m] = acc
        for a in range(d):
            acc = uk[U_XM + a]
            for l in range(15):
                acc += uk[U_K + a * 15 + l] * (uk[U_OBS + l] - uk[U_YM + l])
            uk[U_MEAN + a] = acc
        for a in range(d):
            for b in range(d):
                acc = uk[U_PXX + a * DM + b]
                for l in range(15):
                    acc -= uk[U_PXY + a * 15 + l] * uk[U_K + b * 15 + l]
                uk[U_P + a * DM + b] = acc
        return 0

    @jit
    def step_ukf(fodf, rank, A_vf, point, old, restart, R, prm, nxt, q, y, uk, rng_seed, s, half):
        to_index(A_vf, point, q)
        trilinear(fodf, q, y, 16, False)
        for l in range(15):
            uk[U_OBS + l] = y[l + 1]
        if restart == 0:
            ukf_kinit(rank, q, R, uk)
        info = ukf_update(uk, R, prm)
        nxt[0] = Z
        nxt[1] = Z
        nxt[2] = Z
        if info != 0:
            return info
        lam_min = prm[13]
        # UKFFodf.select_next_dir: unit directions aligned with old_dir (state modified), candidates dir lambda^1/4
        for i in range(3):
            uk[U_BEST + 3 * i] = Z
            uk[U_BEST + 3 * i + 1] = Z
            uk[U_BEST + 3 * i + 2] = Z
        for i in range(R):
            b = U_MEAN + 4 * i
            x, yy, z = uk[b], uk[b + 1], uk[b + 2]
            n = math.sqrt(x * x + yy * yy + z * z)
            if n != Z:
                x, yy, z = x / n, yy / n, z / n
                if x * old[0] + yy * old[1] + z * old[2] < Z:
                    x, yy, z = -x, -yy, -z
                uk[b], uk[b + 1], uk[b + 2] = x, yy, z
            uk[b + 3] = max(uk[b + 3], lam_min)
            if uk[b + 3] > TENTH:
                sc = uk[b + 3] ** QUARTER
                uk[U_BEST + 3 * i] = sc * x
                uk[U_BEST + 3 * i + 1] = sc * yy
                uk[U_BEST + 3 * i + 2] = sc * z
        # Gaussian.calculate_probabilities (aligned_direction + exp(-1/2 ((angle - exp) / sigma)^2), angle < 50).
        # bonndit evaluates exp in double: a weight is 0 (candidate impossible) once 1/2 e^2 exceeds double's
        # underflow (~745.13; ~38.6 deg for sigma 1). The normalised weights are computed relative to the best
        # candidate, exp(-1/2 (e^2 - e_min^2)), so that float32 (underflow at ~14 deg) decides exactly as double.
        on = math.sqrt(old[0] * old[0] + old[1] * old[1] + old[2] * old[2])
        e2_min = f(1e30)
        for i in range(3):
            vx, vy, vz = uk[U_BEST + 3 * i], uk[U_BEST + 3 * i + 1], uk[U_BEST + 3 * i + 2]
            vn = math.sqrt(vx * vx + vy * vy + vz * vz)
            e2 = -ONE                              # -1: weight 0
            if vn != Z and vn == vn:
                cth = (old[0] * vx + old[1] * vy + old[2] * vz) / (on * vn)
                cth = min(max(cth, -ONE), ONE)
                if cth > Z:
                    ang = math.acos(cth) * RAD2DEG
                else:
                    ang = f(180) - math.acos(cth) * RAD2DEG
                    uk[U_BEST + 3 * i], uk[U_BEST + 3 * i + 1], uk[U_BEST + 3 * i + 2] = -vx, -vy, -vz
                if ang < prm[12]:
                    e = (ang - prm[7]) / prm[6]
                    if HALF * e * e < EXP_UNDERFLOW_F64:
                        e2 = e * e
                        e2_min = min(e2_min, e2)
            else:
                uk[U_BEST + 3 * i], uk[U_BEST + 3 * i + 1], uk[U_BEST + 3 * i + 2] = Z, Z, Z
            uk[U_PROB + i] = e2
        total = Z
        for i in range(3):
            e2 = uk[U_PROB + i]
            p = math.exp(-HALF * (e2 - e2_min)) if e2 >= Z else Z
            uk[U_PROB + i] = p
            total += p
        if total == Z:
            return STEP_OK                         # best_fit = 0: stop
        u = rand_uniform(rng_seed, s, half, restart)
        p0, p1 = uk[U_PROB] / total, uk[U_PROB + 1] / total
        c = 2
        if u < p0:
            c = 0
        elif u < p0 + p1:
            c = 1
        nxt[0] = uk[U_BEST + 3 * c]
        nxt[1] = uk[U_BEST + 3 * c + 1]
        nxt[2] = uk[U_BEST + 3 * c + 2]
        return STEP_OK

    # ------------------------------------------------------------------ tracking (tracking_prob)

    @jit
    def main_dir(rank, A_vf, point, out, q):
        """Interpolation.main_dir: rank-field term 0 at the nearest voxel, scaled by lambda^0.25."""
        to_index(A_vf, point, q)
        if not (rank.shape[0] > q[0] > Z and rank.shape[1] > q[1] > Z and rank.shape[2] > q[2] > Z):
            return False
        i0, j0, k0 = int(math.floor(q[0])), int(math.floor(q[1])), int(math.floor(q[2]))
        # nearest of the 8 corners; ties go to the later corner (bonndit: act_dist <= dist)
        bi, bj, bk = i0, j0, k0
        best = f(1e30)
        for di in range(2):
            for dj in range(2):
                for dk in range(2):
                    ex, ey, ez = f(i0 + di) - q[0], f(j0 + dj) - q[1], f(k0 + dk) - q[2]
                    dd = ex * ex + ey * ey + ez * ez
                    if dd <= best:
                        best = dd
                        bi, bj, bk = i0 + di, j0 + dj, k0 + dk
        bi, bj, bk = min(bi, rank.shape[0] - 1), min(bj, rank.shape[1] - 1), min(bk, rank.shape[2] - 1)
        s = rank[bi, bj, bk, 0, 0] ** QUARTER
        out[0] = s * rank[bi, bj, bk, 0, 1]
        out[1] = s * rank[bi, bj, bk, 0, 2]
        out[2] = s * rank[bi, bj, bk, 0, 3]
        return True

    @jit
    def track_half(path, n_max, seed, init, half, fodf, tom, rank, wm, A_vf, A_wm, mode, R, rng_seed, s_idx,
                   prm, lr, old, nxt, q, y, tens, ref, ten, der, testv, uk):
        """One half from the seed into path[:n]; returns n (bonndit forward_tracking incl. its zeroing)."""
        mu, wmmin, step, max_angle = prm[0], prm[1], prm[2], prm[3]
        path[0, 0] = seed[0]
        path[0, 1] = seed[1]
        path[0, 2] = seed[2]
        sgn = ONE if half == 0 else -ONE
        old[0] = sgn * init[0]
        old[1] = sgn * init[1]
        old[2] = sgn * init[2]
        n = n_max
        for k in range(n_max - 1):
            p = path[k]
            to_index(A_wm, p, q)
            if q[0] < Z or q[1] < Z or q[2] < Z or q[0] >= wm.shape[0] or q[1] >= wm.shape[1] or q[2] >= wm.shape[2]:
                n = k
                break
            if not linear(wm, q) > wmmin:
                n = k
                break
            if old[0] + old[1] + old[2] == Z:
                n = k
                break
            if mode == MODE_TOM:
                info = step_tom(tom, A_vf, p, old, nxt, q, ref)
            elif mode == MODE_DEEPREG:
                info = step_deepreg(fodf, tom, A_vf, p, old, k, lr, mu, nxt, q, y, tens, ref, ten, der, testv)
            else:
                info = step_ukf(fodf, rank, A_vf, p, old, k, R, prm, nxt, q, y, uk, rng_seed, s_idx, half)
            if info != 0:
                n = k + 1
                break
            s = nxt[0] + nxt[1] + nxt[2]
            if s == Z or s != s or math.isinf(s):
                n = k
                break
            if nxt[0] * old[0] + nxt[1] * old[1] + nxt[2] * old[2] < Z:
                nxt[0] = -nxt[0]
                nxt[1] = -nxt[1]
                nxt[2] = -nxt[2]
            old[0] = nxt[0]
            old[1] = nxt[1]
            old[2] = nxt[2]
            nn = math.sqrt(nxt[0] * nxt[0] + nxt[1] * nxt[1] + nxt[2] * nxt[2])
            path[k + 1, 0] = p[0] + step * nxt[0] / nn
            path[k + 1, 1] = p[1] + step * nxt[1] / nn
            path[k + 1, 2] = p[2] + step * nxt[2] / nn
            # CurvatureValidator on path[:k] and the current point path[k] (the new point is not used yet)
            if k >= 2:
                lx, ly, lz = path[k - 1, 0] - path[k, 0], path[k - 1, 1] - path[k, 1], path[k - 1, 2] - path[k, 2]
                ln = math.sqrt(lx * lx + ly * ly + lz * lz)
                length = ln
                l = 1
                stop = False
                while length < f(30) and l < k:
                    l += 1
                    sx = path[k - l, 0] - path[k - l + 1, 0]
                    sy = path[k - l, 1] - path[k - l + 1, 1]
                    sz = path[k - l, 2] - path[k - l + 1, 2]
                    sn = math.sqrt(sx * sx + sy * sy + sz * sz)
                    length += sn
                    if ln == Z or sn == Z:
                        ang = f(90)
                    else:
                        c = (lx * sx + ly * sy + lz * sz) / (ln * sn)
                        c = min(max(c, -ONE), ONE)
                        ang = math.acos(c) * RAD2DEG
                    if ang > max_angle:
                        stop = True
                        break
                if stop:
                    n = k + 2
                    break
        return n

    @jit
    def track_seed(s, s_rng, seeds, out, counts, fodf, tom, rank, wm, A_vf, A_wm, mode, R, rng_seed, prm,
                   lr, old, nxt, q, y, tens, ref, ten, der, testv, init, uk):
        counts[s, 0] = 0
        counts[s, 1] = 0
        if not main_dir(rank, A_vf, seeds[s], init, q):
            return
        for half in range(2):
            counts[s, half] = track_half(out[s, half], out.shape[2], seeds[s], init, half, fodf, tom, rank, wm,
                                         A_vf, A_wm, mode, R, rng_seed, s_rng, prm, lr, old, nxt, q, y, tens,
                                         ref, ten, der, testv, uk)

    return dict(s_form=s_form, v_form=v_form, sym_eval=sym_eval, sym_norm=sym_norm, init_max=init_max, grad=grad,
                minimize_single_peak=minimize_single_peak, min_mapping=min_mapping, optimize_tensor=optimize_tensor,
                trilinear=trilinear, linear=linear, step_tom=step_tom, step_deepreg=step_deepreg, step_ukf=step_ukf,
                ukf_update=ukf_update, ukf_kinit=ukf_kinit, rand_uniform=rand_uniform, main_dir=main_dir,
                track_half=track_half, track_seed=track_seed)
