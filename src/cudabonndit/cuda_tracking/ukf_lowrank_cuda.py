from __future__ import annotations

import math
import warnings

import torch as T
from numba import cuda

try:
    from numba.core.errors import NumbaPerformanceWarning

    warnings.filterwarnings("ignore", category=NumbaPerformanceWarning)
except Exception:
    # If numba internals change, keep functionality without warning suppression.
    pass


@cuda.jit
def pack_lowrank_dirs_kernel(
    mean,
    current_dirs,
    valid,
    out,
    rank: int,
    lambda_min: float,
    lambda_scale_threshold: float,
    eps: float,
    use_current: int,
):
    """Pack up to 3 candidate directions from LowRank UKF state.

    mean: [N, 4*rank] (float32)
    current_dirs: [N, 3] (float32) (ignored if use_current==0)
    valid: [N] (bool)
    out: [N, 9] (float32)

    For each component i:
      d = mean[4*i:4*i+3] normalized
      lam = clamp(mean[4*i+3], lambda_min)
      scale = lam**0.25 if lam > lambda_scale_threshold else 0
      cand = d * scale
      optionally flip sign to match current direction
    """

    idx = cuda.grid(1)
    n = out.shape[0]
    if idx >= n:
        return

    if not valid[idx]:
        for k in range(9):
            out[idx, k] = 0.0
        return

    max_components = 3
    if rank < max_components:
        max_components = rank

    cx = 0.0
    cy = 0.0
    cz = 0.0
    if use_current != 0:
        cx = float(current_dirs[idx, 0])
        cy = float(current_dirs[idx, 1])
        cz = float(current_dirs[idx, 2])

    for i in range(max_components):
        base = 4 * i
        dx = float(mean[idx, base + 0])
        dy = float(mean[idx, base + 1])
        dz = float(mean[idx, base + 2])

        nrm = math.sqrt(dx * dx + dy * dy + dz * dz)
        if nrm > eps:
            inv = 1.0 / nrm
            dx *= inv
            dy *= inv
            dz *= inv

        lam = float(mean[idx, base + 3])
        if lam < lambda_min:
            lam = lambda_min

        scale = 0.0
        if lam > lambda_scale_threshold:
            scale = lam ** 0.25

        candx = dx * scale
        candy = dy * scale
        candz = dz * scale

        if use_current != 0:
            dot = candx * cx + candy * cy + candz * cz
            if dot < 0.0:
                candx = -candx
                candy = -candy
                candz = -candz

        out[idx, 3 * i + 0] = candx
        out[idx, 3 * i + 1] = candy
        out[idx, 3 * i + 2] = candz

    # Zero-fill remaining slots if rank<3
    for j in range(max_components, 3):
        out[idx, 3 * j + 0] = 0.0
        out[idx, 3 * j + 1] = 0.0
        out[idx, 3 * j + 2] = 0.0


def pack_lowrank_dirs(
    *,
    mean: T.Tensor,
    current_dirs: T.Tensor | None,
    valid: T.Tensor | None,
    rank: int,
    lambda_min: float,
    lambda_scale_threshold: float,
    eps: float,
) -> T.Tensor:
    """Python wrapper for pack_lowrank_dirs_kernel.

    Returns: [N, 9] float32 on CUDA.
    """

    if not isinstance(mean, T.Tensor):
        raise TypeError("mean must be a torch.Tensor")

    mean = mean.contiguous().to(device="cuda", dtype=T.float32)
    n = mean.shape[0]

    if valid is None:
        valid = T.ones((n,), device="cuda", dtype=T.bool)
    else:
        valid = valid.to(device="cuda", dtype=T.bool).contiguous()

    use_current = 0
    if current_dirs is None:
        current_dirs = T.zeros((n, 3), device="cuda", dtype=T.float32)
    else:
        current_dirs = current_dirs.to(device="cuda", dtype=T.float32).contiguous()
        use_current = 1

    out = T.empty((n, 9), device="cuda", dtype=T.float32)

    threads = 256
    blocks = (n + threads - 1) // threads
    pack_lowrank_dirs_kernel[blocks, threads](
        mean,
        current_dirs,
        valid,
        out,
        int(rank),
        float(lambda_min),
        float(lambda_scale_threshold),
        float(eps),
        int(use_current),
    )
    return out
