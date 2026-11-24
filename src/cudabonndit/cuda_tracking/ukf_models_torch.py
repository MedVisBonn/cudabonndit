import math
from dataclasses import dataclass
from typing import Literal, Optional, Tuple

import torch

from cudabonndit.utils import tensor as bdt
from .hota_cuda import hota_sym_eval


def _as_cuda_f32(x: torch.Tensor) -> torch.Tensor:
    return x.to(device="cuda", dtype=torch.float32, non_blocking=True)


def _unit(v: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    den = torch.linalg.norm(v, dim=-1, keepdim=True)
    return torch.where(den > eps, v / den, v)


def _exponent_matrix(order: int, device: str = "cuda") -> torch.Tensor:
    # bdt.CINDEX[order] is a Python list of [ix,iy,iz]
    exps = torch.tensor(bdt.CINDEX[order], dtype=torch.float32, device=device)
    return exps


def _multiplier(order: int, device: str = "cuda") -> torch.Tensor:
    return torch.tensor(bdt.MULTIPLIER[order], dtype=torch.float32, device=device)


def power3(v: torch.Tensor, order: int) -> torch.Tensor:
    """Compute symmetric-tensor monomials v0^ix v1^iy v2^iz for all counted indices."""
    exps = _exponent_matrix(order, device=v.device)  # [L,3]
    # [N,1,3] ** [1,L,3] -> [N,L,3] then product -> [N,L]
    vv = (v[:, None, :] ** exps[None, :, :]).prod(dim=-1)
    return vv


@dataclass
class UKFConfig:
    q: float = 1e-4
    r: float = 1e-2
    p0: float = 1e-1
    alpha: float = 1e-3
    beta: float = 2.0
    kappa: float = 0.0
    eps: float = 1e-6


class _BaseUKFModel:
    def __init__(self, cfg: UKFConfig):
        self.cfg = cfg

    @property
    def dim_x(self) -> int:
        raise NotImplementedError

    @property
    def dim_z(self) -> int:
        raise NotImplementedError

    def constrain_x(self, x: torch.Tensor) -> torch.Tensor:
        return x

    def h(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class FODFCoeffModel(_BaseUKFModel):
    def __init__(self, cfg: UKFConfig, *, order: int = 4, rank: int = 3, lambda_min: float = 0.01):
        super().__init__(cfg)
        if order not in (4, 6):
            raise ValueError("order must be 4 or 6")
        self.order = order
        self.rank = rank
        self.lambda_min = float(lambda_min)
        self._L = bdt.LENGTH[order]

    @property
    def dim_x(self) -> int:
        return 4 * self.rank

    @property
    def dim_z(self) -> int:
        return self._L

    def constrain_x(self, x: torch.Tensor) -> torch.Tensor:
        # x: [..., 4r] => for each component: (dir xyz, lambda)
        x = x.clone()
        for j in range(self.rank):
            d = x[..., j * 4 : j * 4 + 3]
            x[..., j * 4 : j * 4 + 3] = _unit(d, self.cfg.eps)
            lam = x[..., j * 4 + 3]
            x[..., j * 4 + 3] = torch.clamp(lam, min=self.lambda_min)
        return x

    def h(self, x: torch.Tensor) -> torch.Tensor:
        # x: [*, 4r] -> z: [*, L]
        out = None
        for j in range(self.rank):
            d = x[..., j * 4 : j * 4 + 3]
            lam = x[..., j * 4 + 3 : j * 4 + 4]
            # Legacy equivalence: hota_*_sym_eval(res, lam, dir) returns the reduced-basis coefficient vector.
            basis = hota_sym_eval(d.reshape(-1, 3), lam.reshape(-1), self.order).reshape(*d.shape[:-1], -1)
            contrib = basis
            out = contrib if out is None else (out + contrib)
        return out if out is not None else x.new_zeros((*x.shape[:-1], self._L))


class _SampledFODFBase(_BaseUKFModel):
    def __init__(self, cfg: UKFConfig, *, order: int, sample_dirs: torch.Tensor):
        super().__init__(cfg)
        if order not in (4, 6):
            raise ValueError("order must be 4 or 6")
        self.order = order
        self.sample_dirs = _unit(_as_cuda_f32(sample_dirs))  # [M,3]
        ones = torch.ones((int(self.sample_dirs.shape[0]),), device="cuda", dtype=self.sample_dirs.dtype)
        p = hota_sym_eval(self.sample_dirs, ones, order)
        self._basis = p * _multiplier(order, device="cuda")[None, :]
        # basis: [M,L]

    @property
    def dim_z(self) -> int:
        return int(self.sample_dirs.shape[0])

    def z_from_coeffs(self, coeffs: torch.Tensor) -> torch.Tensor:
        # coeffs: [N,L] -> [N,M]
        coeffs = _as_cuda_f32(coeffs)
        return coeffs @ self._basis.t()


class WatsonSampleModel(_SampledFODFBase):
    def __init__(self, cfg: UKFConfig, *, order: int, rank: int, sample_dirs: torch.Tensor, lambda_min: float = 0.01):
        super().__init__(cfg, order=order, sample_dirs=sample_dirs)
        self.rank = rank
        self.lambda_min = float(lambda_min)

    @property
    def dim_x(self) -> int:
        # [log_kappa, lambda, dirx,diry,dirz] per component
        return 5 * self.rank

    def constrain_x(self, x: torch.Tensor) -> torch.Tensor:
        x = x.clone()
        for j in range(self.rank):
            # clamp lambda
            x[..., j * 5 + 1] = torch.clamp(x[..., j * 5 + 1], min=self.lambda_min)
            d = x[..., j * 5 + 2 : j * 5 + 5]
            x[..., j * 5 + 2 : j * 5 + 5] = _unit(d, self.cfg.eps)
        return x

    def h(self, x: torch.Tensor) -> torch.Tensor:
        # predicted sampled fODF values [*, M]
        u = self.sample_dirs  # [M,3]
        out = None
        for j in range(self.rank):
            log_k = x[..., j * 5 + 0 : j * 5 + 1]
            lam = x[..., j * 5 + 1 : j * 5 + 2]
            d = x[..., j * 5 + 2 : j * 5 + 5]
            kappa = torch.exp(torch.clamp(log_k, min=-10.0, max=10.0))
            # dot: [*, M]
            dot = (d[..., None, :] * u[None, ...]).sum(dim=-1)
            val = torch.exp(kappa * (dot * dot))
            contrib = lam * val
            out = contrib if out is None else (out + contrib)
        return out


class BinghamSampleModel(_SampledFODFBase):
    def __init__(
        self,
        cfg: UKFConfig,
        *,
        order: int,
        rank: int,
        sample_dirs: torch.Tensor,
        lambda_min: float = 0.01,
    ):
        super().__init__(cfg, order=order, sample_dirs=sample_dirs)
        self.rank = rank
        self.lambda_min = float(lambda_min)

    @property
    def dim_x(self) -> int:
        # [lambda, log_kappa, log_beta, dirx,diry,dirz] per component
        return 6 * self.rank

    def constrain_x(self, x: torch.Tensor) -> torch.Tensor:
        x = x.clone()
        for j in range(self.rank):
            x[..., j * 6 + 0] = torch.clamp(x[..., j * 6 + 0], min=self.lambda_min)
            d = x[..., j * 6 + 3 : j * 6 + 6]
            x[..., j * 6 + 3 : j * 6 + 6] = _unit(d, self.cfg.eps)
        return x

    def h(self, x: torch.Tensor) -> torch.Tensor:
        u = self.sample_dirs  # [M,3]
        out = None
        for j in range(self.rank):
            lam = x[..., j * 6 + 0 : j * 6 + 1]
            log_k = x[..., j * 6 + 1 : j * 6 + 2]
            log_b = x[..., j * 6 + 2 : j * 6 + 3]
            d = x[..., j * 6 + 3 : j * 6 + 6]

            kappa = torch.exp(torch.clamp(log_k, min=-10.0, max=10.0))
            beta = torch.exp(torch.clamp(log_b, min=-10.0, max=10.0))

            # Build an arbitrary orthonormal frame (d, e1, e2)
            a = torch.tensor([1.0, 0.0, 0.0], device=d.device, dtype=d.dtype)
            a = a.expand_as(d)
            use_alt = torch.abs(d[..., 0]) > 0.9
            a = torch.where(use_alt[..., None], torch.tensor([0.0, 1.0, 0.0], device=d.device, dtype=d.dtype), a)
            e1 = torch.linalg.cross(d, a)
            e1 = _unit(e1, self.cfg.eps)
            e2 = torch.linalg.cross(d, e1)

            dot0 = (d[..., None, :] * u[None, ...]).sum(dim=-1)
            dot1 = (e1[..., None, :] * u[None, ...]).sum(dim=-1)
            # simple bingham-like exponent: favor main axis and one secondary axis
            expo = kappa * (dot0 * dot0) + beta * (dot1 * dot1)
            val = torch.exp(expo)
            contrib = lam * val
            out = contrib if out is None else (out + contrib)
        return out


def fibonacci_sphere(n: int, device: str = "cuda") -> torch.Tensor:
    i = torch.arange(n, device=device, dtype=torch.float32)
    phi = math.pi * (3.0 - math.sqrt(5.0))
    y = 1.0 - (i / (n - 1)) * 2.0
    radius = torch.sqrt(torch.clamp(1.0 - y * y, min=0.0))
    theta = phi * i
    x = torch.cos(theta) * radius
    z = torch.sin(theta) * radius
    return torch.stack([x, y, z], dim=-1)


@dataclass
class UKFState:
    mean: torch.Tensor  # [N, dx]
    cov: torch.Tensor   # [N, dx, dx]


def ukf_update(model: _BaseUKFModel, state: UKFState, z: torch.Tensor, valid: Optional[torch.Tensor] = None) -> UKFState:
    cfg = model.cfg

    mean = _as_cuda_f32(state.mean)
    cov = _as_cuda_f32(state.cov)
    z = _as_cuda_f32(z)

    if valid is None:
        valid = torch.ones(mean.shape[0], device=mean.device, dtype=torch.bool)
    else:
        valid = valid.to(device=mean.device, dtype=torch.bool)

    if valid.sum() == 0:
        return UKFState(mean=mean, cov=cov)

    idx = torch.nonzero(valid, as_tuple=False).squeeze(1)
    m = mean[idx]
    P = cov[idx]
    zz = z[idx]

    n = m.shape[1]
    alpha = cfg.alpha
    beta = cfg.beta
    kappa = cfg.kappa

    lam = alpha * alpha * (n + kappa) - n
    c = n + lam

    w_m0 = lam / c
    w_c0 = w_m0 + (1.0 - alpha * alpha + beta)
    w_i = 1.0 / (2.0 * c)

    # Cholesky: [Nv, n, n]
    jitter = cfg.eps * torch.eye(n, device=m.device, dtype=m.dtype).unsqueeze(0)
    L = torch.linalg.cholesky(P + jitter)
    S = math.sqrt(c) * L

    # Sigma points: [Nv, 2n+1, n]
    X0 = m[:, None, :]
    # expand S columns into +/- points
    cols = S.transpose(1, 2)  # [Nv, n, n], treat second dim as "point index"
    Xp = (m[:, None, :] + cols)
    Xm = (m[:, None, :] - cols)
    X = torch.cat([X0, Xp, Xm], dim=1)
    X = model.constrain_x(X)

    # Prediction: f(x)=x
    x_mean = w_m0 * X[:, 0, :]
    x_mean = x_mean + w_i * X[:, 1:, :].sum(dim=1)
    x_mean = model.constrain_x(x_mean)

    dx0 = X[:, 0, :] - x_mean
    Pxx = w_c0 * (dx0[:, :, None] @ dx0[:, None, :])
    dxi = X[:, 1:, :] - x_mean[:, None, :]
    Pxx = Pxx + w_i * (dxi.transpose(1, 2) @ dxi)
    Pxx = Pxx + cfg.q * torch.eye(n, device=m.device, dtype=m.dtype).unsqueeze(0)

    # Observation sigma
    Y = model.h(X.reshape(-1, n)).reshape(X.shape[0], X.shape[1], -1)
    y_mean = w_m0 * Y[:, 0, :]
    y_mean = y_mean + w_i * Y[:, 1:, :].sum(dim=1)

    dy0 = Y[:, 0, :] - y_mean
    Pyy = w_c0 * (dy0[:, :, None] @ dy0[:, None, :])
    dyi = Y[:, 1:, :] - y_mean[:, None, :]
    Pyy = Pyy + w_i * (dyi.transpose(1, 2) @ dyi)
    Pyy = Pyy + cfg.r * torch.eye(y_mean.shape[1], device=m.device, dtype=m.dtype).unsqueeze(0)

    Pxy = w_c0 * (dx0[:, :, None] @ dy0[:, None, :])
    Pxy = Pxy + w_i * (dxi.transpose(1, 2) @ dyi)

    # Kalman gain K = Pxy @ inv(Pyy)
    K = torch.linalg.solve(Pyy, Pxy.transpose(1, 2)).transpose(1, 2)

    innov = (zz - y_mean)
    m_new = x_mean + (K @ innov[:, :, None]).squeeze(-1)
    m_new = model.constrain_x(m_new)

    P_new = Pxx - K @ Pyy @ K.transpose(1, 2)

    mean[idx] = m_new
    cov[idx] = P_new
    return UKFState(mean=mean, cov=cov)
