from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

import torch as T

from .dirGetter import DirectionGetterLowRank
from .ukf_models_torch import (
    BinghamSampleModel,
    FODFCoeffModel,
    UKFConfig,
    UKFState,
    WatsonSampleModel,
    fibonacci_sphere,
    ukf_update,
)


UKFModelName = Literal["fodf", "watson", "bingham"]


@dataclass
class UKFDirectionGetterConfig:
    model: UKFModelName = "fodf"
    rank: int = 3
    order: int = 4
    samples: int = 64
    q: float = 1e-4
    r: float = 1e-2
    p0: float = 1e-1
    alpha: float = 1e-3
    beta: float = 2.0
    kappa: float = 0.0


class DirectionGetterUKF:
    """UKF-based direction getter.

    Uses the existing LowRank NN to produce an initial set of directions (3 dirs) and
    maintains a UKF state per-seed/streamline to update directions from the observed
    fODF coefficients at the current position.

    - model='fodf' uses coefficient-space observation (15/28 dims).
    - model in {'watson','bingham'} uses sampled observation (M sample directions).
    """

    def __init__(self, nn_weights: str, fodf_interpolator, cfg: UKFDirectionGetterConfig):
        self.base = DirectionGetterLowRank(nn_weights, fodf_interpolator)
        self.fodf = fodf_interpolator
        self.cfg = cfg
        self._state: Optional[UKFState] = None

        ukf_cfg = UKFConfig(
            q=cfg.q,
            r=cfg.r,
            p0=cfg.p0,
            alpha=cfg.alpha,
            beta=cfg.beta,
            kappa=cfg.kappa,
        )

        if cfg.model == "fodf":
            self.model = FODFCoeffModel(ukf_cfg, order=cfg.order, rank=cfg.rank)
            self._obs_mode = "coeffs"
        else:
            sample_dirs = fibonacci_sphere(cfg.samples, device="cuda")
            if cfg.model == "watson":
                self.model = WatsonSampleModel(ukf_cfg, order=cfg.order, rank=cfg.rank, sample_dirs=sample_dirs)
            else:
                self.model = BinghamSampleModel(ukf_cfg, order=cfg.order, rank=cfg.rank, sample_dirs=sample_dirs)
            self._obs_mode = "samples"

    @T.no_grad()
    def init_dirs(self, seeds):
        # Initialize from NN directions
        possible = self.base.get_directions(seeds)  # [N,9]
        n = possible.shape[0]

        if self.cfg.model == "fodf":
            # state: [dir,lam] * rank
            x = T.zeros((n, self.model.dim_x), device="cuda", dtype=T.float32)
            for j in range(self.cfg.rank):
                d = possible[:, j * 3 : (j + 1) * 3]
                lam = T.linalg.norm(d, dim=-1, keepdim=True)
                d = T.where(lam > 0, d / lam, d)
                x[:, j * 4 : j * 4 + 3] = d
                x[:, j * 4 + 3 : j * 4 + 4] = T.clamp(lam, min=0.01)
        elif self.cfg.model == "watson":
            x = T.zeros((n, self.model.dim_x), device="cuda", dtype=T.float32)
            for j in range(self.cfg.rank):
                d = possible[:, j * 3 : (j + 1) * 3]
                lam = T.linalg.norm(d, dim=-1, keepdim=True)
                d = T.where(lam > 0, d / lam, d)
                x[:, j * 5 + 0 : j * 5 + 1] = 0.0  # log_kappa
                x[:, j * 5 + 1 : j * 5 + 2] = T.clamp(lam, min=0.01)
                x[:, j * 5 + 2 : j * 5 + 5] = d
        else:
            x = T.zeros((n, self.model.dim_x), device="cuda", dtype=T.float32)
            for j in range(self.cfg.rank):
                d = possible[:, j * 3 : (j + 1) * 3]
                lam = T.linalg.norm(d, dim=-1, keepdim=True)
                d = T.where(lam > 0, d / lam, d)
                x[:, j * 6 + 0 : j * 6 + 1] = T.clamp(lam, min=0.01)
                x[:, j * 6 + 1 : j * 6 + 2] = 0.0  # log_kappa
                x[:, j * 6 + 2 : j * 6 + 3] = 0.0  # log_beta
                x[:, j * 6 + 3 : j * 6 + 6] = d

        x = self.model.constrain_x(x)
        eye = T.eye(self.model.dim_x, device="cuda", dtype=T.float32).unsqueeze(0)
        P = (eye * float(self.cfg.p0)).repeat(n, 1, 1).contiguous()
        self._state = UKFState(mean=x, cov=P)

        # Return initial primary direction (first component)
        return x[:, 0:3]

    @T.no_grad()
    def get_directions(self, position):
        if self._state is None:
            # Fallback; should be initialized via init_dirs in Tracking.
            possible = self.base.get_directions(position)
            return possible

        coeffs = self.fodf(position)  # [N, L]
        if self._obs_mode == "coeffs":
            z = coeffs
        else:
            z = self.model.z_from_coeffs(coeffs)

        self._state = ukf_update(self.model, self._state, z)

        x = self._state.mean
        # Convert state to 3 directions (scaled by lambda so selector sees magnitude)
        out = T.zeros((x.shape[0], 9), device=x.device, dtype=x.dtype)
        if self.cfg.model == "fodf":
            for j in range(self.cfg.rank):
                d = x[:, j * 4 : j * 4 + 3]
                lam = x[:, j * 4 + 3 : j * 4 + 4]
                out[:, j * 3 : (j + 1) * 3] = d * lam
        elif self.cfg.model == "watson":
            for j in range(self.cfg.rank):
                lam = x[:, j * 5 + 1 : j * 5 + 2]
                d = x[:, j * 5 + 2 : j * 5 + 5]
                out[:, j * 3 : (j + 1) * 3] = d * lam
        else:
            for j in range(self.cfg.rank):
                lam = x[:, j * 6 + 0 : j * 6 + 1]
                d = x[:, j * 6 + 3 : j * 6 + 6]
                out[:, j * 3 : (j + 1) * 3] = d * lam

        out = T.nan_to_num(out)
        return out
