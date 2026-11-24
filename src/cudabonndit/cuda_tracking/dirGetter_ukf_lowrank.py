from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch as T

from .hota_cuda import hota_sym_eval
from .ukf_lowrank_cuda import pack_lowrank_dirs


@dataclass
class UKFLowRankLegacyConfig:
    order: int = 4
    dim_model: int = 8
    pnoise: tuple[float, float, float, float] = (0.005, 0.005, 0.005, 0.1)
    mnoise: float = 0.006
    kappa: float = 0.03
    p0: float = 0.01
    lambda_min: float = 0.01
    lambda_scale_threshold: float = 0.1
    eps: float = 1e-6


class DirectionGetterUKFLowRankLegacy:
    """Prob-tracking compatible UKF LowRank direction getter (UKFFodf + fODFModel).

    This ports the legacy UKF used in bonndit:
    - Sigma points: Cholesky + sqrt(n+kappa) scaling (kappa=0.03) with convex weights.
    - State layout per tensor: [dirx, diry, dirz, lambda] repeated rank times (dim_model = 4*rank).
    - Observation: fODF coefficients (L=15 for order=4, L=28 for order=6) computed via hota_sym_eval and summed over rank.
    - Noise: process noise uses a 4-vector repeated along the diagonal; measurement noise is scalar repeated.

    Requires:
    - vector_field interpolator producing channels in the same layout as rank*.nrrd:
      channel index = a*rank + i where a in {0:lambda,1:x,2:y,3:z} and i is component.
    - fodf interpolator producing coefficient vectors with first coefficient already removed (matches bonndit/prob-tracking).
    """

    def __init__(self, vector_field_interpolator, fodf_interpolator, cfg: UKFLowRankLegacyConfig):
        if cfg.order not in (4, 6):
            raise ValueError("order must be 4 or 6")
        if cfg.dim_model % 4 != 0:
            raise ValueError("dim_model must be a multiple of 4")

        self.vfield = vector_field_interpolator
        self.fodf = fodf_interpolator
        self.cfg = cfg

        # Validate config against provided vector field channels early.
        vf_channels = getattr(self.vfield, "channels", None)
        if vf_channels is not None:
            needed = int(self.cfg.dim_model)
            if int(vf_channels) < needed:
                raise ValueError(
                    f"vector field has {vf_channels} channels but cfg.dim_model={needed} requires at least {needed}. "
                    "Use a matching rank field (channels=4*rank) or let fast-track infer --ukf_rank from the file."
                )

        self._mean: Optional[T.Tensor] = None  # [N, dx]
        self._cov: Optional[T.Tensor] = None   # [N, dx, dx]

        self._valid: Optional[T.Tensor] = None
        self._current_dirs: Optional[T.Tensor] = None

    def set_valid_mask(self, valid: T.Tensor) -> None:
        self._valid = valid

    def set_current_dirs(self, current_dirs: T.Tensor) -> None:
        self._current_dirs = current_dirs

    @T.no_grad()
    def init_dirs(self, seeds: T.Tensor) -> T.Tensor:
        # seeds: numpy or torch, expected shape [N,4] (homogeneous) or [N,3]
        if not isinstance(seeds, T.Tensor):
            seeds = T.as_tensor(seeds)

        seeds = seeds.to(device="cuda", dtype=T.float32)
        if seeds.shape[1] == 3:
            ones = T.ones((seeds.shape[0], 1), device=seeds.device, dtype=seeds.dtype)
            seeds = T.cat([seeds, ones], dim=1)

        vf = self.vfield(seeds)  # [N, C]
        n = vf.shape[0]
        dx = int(self.cfg.dim_model)
        rank = dx // 4

        if vf.shape[1] < 4 * rank:
            raise ValueError(
                f"vector field has {vf.shape[1]} channels but needs at least {4 * rank} for rank={rank}"
            )

        mean = T.zeros((n, dx), device="cuda", dtype=T.float32)
        for i in range(rank):
            lam = vf[:, i]
            dx_i = vf[:, rank + i]
            dy_i = vf[:, 2 * rank + i]
            dz_i = vf[:, 3 * rank + i]
            mean[:, 4 * i + 0] = dx_i
            mean[:, 4 * i + 1] = dy_i
            mean[:, 4 * i + 2] = dz_i
            mean[:, 4 * i + 3] = lam

        mean = self._constrain_state(mean)

        eye = T.eye(dx, device="cuda", dtype=T.float32).unsqueeze(0)
        cov = (eye * float(self.cfg.p0)).repeat(n, 1, 1).contiguous()

        self._mean = mean
        self._cov = cov

        # Return primary direction (first tensor) normalized.
        d0 = mean[:, 0:3]
        d0 = self._unit(d0)
        return d0

    @T.no_grad()
    def get_directions(self, position: T.Tensor) -> T.Tensor:
        if self._mean is None or self._cov is None:
            # Should not happen in Tracking (calls init_dirs), but keep a safe fallback.
            raise RuntimeError("UKF LowRank state is not initialized; call init_dirs first")

        if not isinstance(position, T.Tensor):
            position = T.as_tensor(position)
        position = position.to(device="cuda", dtype=T.float32)

        # Observations: fODF coefficients at current position.
        z = self.fodf(position)  # [N, L]

        valid = self._valid
        if valid is None:
            valid = T.ones((self._mean.shape[0],), device="cuda", dtype=T.bool)
        else:
            valid = valid.to(device="cuda", dtype=T.bool)

        self._mean, self._cov = _legacy_ukf_update_fodf(
            mean=self._mean,
            cov=self._cov,
            z=z,
            valid=valid,
            order=int(self.cfg.order),
            pnoise=T.tensor(self.cfg.pnoise, device="cuda", dtype=T.float32),
            mnoise=float(self.cfg.mnoise),
            kappa=float(self.cfg.kappa),
            lambda_min=float(self.cfg.lambda_min),
            eps=float(self.cfg.eps),
        )

        # Convert updated state to candidate directions (rank components).
        dx = self._mean.shape[1]
        rank = dx // 4
        out = pack_lowrank_dirs(
            mean=self._mean,
            current_dirs=self._current_dirs,
            valid=valid,
            rank=int(rank),
            lambda_min=float(self.cfg.lambda_min),
            lambda_scale_threshold=float(self.cfg.lambda_scale_threshold),
            eps=float(self.cfg.eps),
        )
        return T.nan_to_num(out)

    def _unit(self, v: T.Tensor) -> T.Tensor:
        den = T.linalg.norm(v, dim=-1, keepdim=True)
        return T.where(den > self.cfg.eps, v / den, v)

    def _constrain_state(self, x: T.Tensor) -> T.Tensor:
        # x: [N, dx]
        x = x.clone()
        rank = x.shape[1] // 4
        for i in range(rank):
            d = x[:, 4 * i : 4 * i + 3]
            x[:, 4 * i : 4 * i + 3] = self._unit(d)
            x[:, 4 * i + 3] = T.clamp(x[:, 4 * i + 3], min=float(self.cfg.lambda_min))
        return x


@T.no_grad()
def _legacy_ukf_update_fodf(
    *,
    mean: T.Tensor,
    cov: T.Tensor,
    z: T.Tensor,
    valid: T.Tensor,
    order: int,
    pnoise: T.Tensor,
    mnoise: float,
    kappa: float,
    lambda_min: float,
    eps: float,
):
    """Vectorized legacy UKF update matching bonndit.tracking.kalman.Kalman + fODFModel.

    Uses convex weights with kappa (no alpha/beta).
    """

    if order not in (4, 6):
        raise ValueError("order must be 4 or 6")

    mean = mean.to(device="cuda", dtype=T.float32)
    cov = cov.to(device="cuda", dtype=T.float32)
    z = z.to(device="cuda", dtype=T.float32)
    valid = valid.to(device="cuda", dtype=T.bool)

    if valid.sum() == 0:
        return mean, cov

    idx = T.nonzero(valid, as_tuple=False).squeeze(1)
    m = mean[idx]
    P = cov[idx]
    z_m = z[idx]

    M, dx = m.shape
    n = float(dx)

    # Weights / scaling match bonndit Kalman(KAPPA=0.03)
    c = n + float(kappa)
    w0 = float(kappa) / c
    wi = 1.0 / (2.0 * c)
    scale = (c) ** 0.5

    # Ensure SPD for Cholesky
    eye = T.eye(dx, device=m.device, dtype=m.dtype).unsqueeze(0)
    P_spd = P + eye * float(eps)
    L = T.linalg.cholesky(P_spd)  # lower, P = L L^T
    # Sigma points are mean +- the COLUMNS of sqrt(n + kappa) L (bonndit Kalman.compute_sigma_points adds
    # P_M[:, k] to sigma point k). Using the rows of L instead gives a spread of L^T L != P.
    U = L * float(scale)   # U[:, :, i] below is column i of L

    # Sigma points: [M, 2dx+1, dx]
    ns = 2 * dx + 1
    X = T.empty((M, ns, dx), device=m.device, dtype=m.dtype)
    X[:, 0, :] = m
    # broadcast mean
    m_exp = m[:, None, :]
    for i in range(dx):
        delta = U[:, :, i]
        X[:, 1 + i, :] = m_exp[:, 0, :] + delta
        X[:, 1 + dx + i, :] = m_exp[:, 0, :] - delta

    # Constrain sigma points (normalize dirs, clamp lambdas)
    X = _constrain_sigma_points(X, lambda_min=lambda_min, eps=eps)

    # Predicted mean
    x0 = X[:, 0, :]
    x_rest = X[:, 1:, :]
    x_bar = w0 * x0 + wi * x_rest.sum(dim=1)

    # Deviations
    Xd = X - x_bar[:, None, :]

    # Process noise (repeat 4-vector along diagonal, modulo)
    if pnoise.numel() == 1:
        q_diag = pnoise.repeat(dx)
    else:
        q_diag = pnoise.repeat(dx // int(pnoise.numel()) + 1)[:dx]
    Q = T.diag_embed(q_diag).to(dtype=m.dtype)

    # P_xx
    P_xx = wi * (Xd[:, 1:, :].transpose(1, 2) @ Xd[:, 1:, :]) + w0 * T.einsum("mi,mj->mij", Xd[:, 0, :], Xd[:, 0, :]) + Q

    # Predict observations for each sigma point
    gamma = _predict_fodf_obs_from_sigma_points(X, order=order, lambda_min=lambda_min, eps=eps)  # [M, ns, L]

    # Predicted observation mean
    g0 = gamma[:, 0, :]
    g_rest = gamma[:, 1:, :]
    y_bar = w0 * g0 + wi * g_rest.sum(dim=1)

    # Observation deviations
    Gd = gamma - y_bar[:, None, :]

    # Measurement noise
    Ldim = gamma.shape[-1]
    R = (T.eye(Ldim, device=m.device, dtype=m.dtype) * float(mnoise)).unsqueeze(0)

    # P_yy and P_xy
    P_yy = wi * (Gd[:, 1:, :].transpose(1, 2) @ Gd[:, 1:, :]) + w0 * T.einsum("mi,mj->mij", Gd[:, 0, :], Gd[:, 0, :]) + R
    P_xy = wi * (Xd[:, 1:, :].transpose(1, 2) @ Gd[:, 1:, :]) + w0 * T.einsum("mi,mj->mij", Xd[:, 0, :], Gd[:, 0, :])

    # Kalman gain: K = P_xy @ inv(P_yy)
    # Use solve for stability: solve(P_yy, P_xy^T)^T
    K_t = T.linalg.solve(P_yy, P_xy.transpose(1, 2))  # [M, L, dx]
    K = K_t.transpose(1, 2)  # [M, dx, L]

    # Update mean and covariance
    resid = (z_m - y_bar)  # [M, L]
    m_new = x_bar + (K @ resid.unsqueeze(-1)).squeeze(-1)
    P_new = P_xx - (P_xy @ K.transpose(1, 2))

    # Final constrain (match fODFModel.constrain)
    m_new = _constrain_state_vec(m_new, lambda_min=lambda_min, eps=eps)

    mean_out = mean.clone()
    cov_out = cov.clone()
    mean_out[idx] = m_new
    cov_out[idx] = P_new

    return mean_out, cov_out


@T.no_grad()
def _constrain_sigma_points(X: T.Tensor, *, lambda_min: float, eps: float) -> T.Tensor:
    # X: [M, ns, dx]
    M, ns, dx = X.shape
    rank = dx // 4
    X2 = X.reshape(-1, dx)

    for i in range(rank):
        d = X2[:, 4 * i : 4 * i + 3]
        den = T.linalg.norm(d, dim=-1, keepdim=True)
        d = T.where(den > eps, d / den, d)
        X2[:, 4 * i : 4 * i + 3] = d
        X2[:, 4 * i + 3] = T.clamp(X2[:, 4 * i + 3], min=lambda_min)

    return X2.reshape(M, ns, dx)


@T.no_grad()
def _constrain_state_vec(x: T.Tensor, *, lambda_min: float, eps: float) -> T.Tensor:
    x = x.clone()
    dx = x.shape[1]
    rank = dx // 4
    for i in range(rank):
        d = x[:, 4 * i : 4 * i + 3]
        den = T.linalg.norm(d, dim=-1, keepdim=True)
        x[:, 4 * i : 4 * i + 3] = T.where(den > eps, d / den, d)
        x[:, 4 * i + 3] = T.clamp(x[:, 4 * i + 3], min=lambda_min)
    return x


@T.no_grad()
def _predict_fodf_obs_from_sigma_points(X: T.Tensor, *, order: int, lambda_min: float, eps: float) -> T.Tensor:
    # X: [M, ns, dx]
    M, ns, dx = X.shape
    rank = dx // 4

    Xf = X.reshape(M * ns, dx)

    out = None
    for i in range(rank):
        d = Xf[:, 4 * i : 4 * i + 3]
        lam = T.clamp(Xf[:, 4 * i + 3], min=lambda_min)
        den = T.linalg.norm(d, dim=-1, keepdim=True)
        d = T.where(den > eps, d / den, d)
        contrib = hota_sym_eval(d.contiguous(), lam.contiguous(), int(order))
        out = contrib if out is None else (out + contrib)

    if out is None:
        raise RuntimeError("rank=0 is invalid")

    Ldim = out.shape[1]
    return out.reshape(M, ns, Ldim)
