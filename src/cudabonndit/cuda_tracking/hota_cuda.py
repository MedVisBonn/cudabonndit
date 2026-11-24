from __future__ import annotations

from typing import Optional

import torch


def _require_cuda_floating(t: torch.Tensor, name: str) -> None:
    if not isinstance(t, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if not t.is_cuda:
        raise ValueError(f"{name} must be a CUDA tensor")
    if t.dtype not in (torch.float32, torch.float64):
        raise ValueError(f"{name} must be float32/float64, got {t.dtype}")


def _get_numba_cuda():
    try:
        from numba import cuda  # type: ignore

        return cuda
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "Numba CUDA is required for hota tensor basis evaluation. "
            "Install numba and ensure a CUDA driver is available."
        ) from e


def _torch_to_numba_device_array(cuda, t: torch.Tensor):
    if hasattr(cuda, "from_dlpack"):
        dlpack_capsule = torch.utils.dlpack.to_dlpack(t)
        return cuda.from_dlpack(dlpack_capsule)

    if hasattr(t, "__cuda_array_interface__"):
        return cuda.as_cuda_array(t)

    raise RuntimeError(
        "Cannot pass torch CUDA tensor to Numba. "
        "Your Numba/PyTorch combination does not support DLPack interop."
    )


_KERNELS: Optional[tuple[object, object]] = None


def _get_kernels():
    global _KERNELS
    if _KERNELS is not None:
        return _KERNELS

    cuda = _get_numba_cuda()

    @cuda.jit
    def hota_4o3d_sym_eval(out, scale, points):
        i = cuda.grid(1)
        if i >= points.shape[0]:
            return

        x = points[i, 0]
        y = points[i, 1]
        z = points[i, 2]
        s = scale[i]

        v00 = x * x
        v01 = x * y
        v02 = x * z
        v11 = y * y
        v12 = y * z
        v22 = z * z

        out[i, 0] = s * (v00 * v00)
        out[i, 1] = s * (v00 * v01)
        out[i, 2] = s * (v00 * v02)
        out[i, 3] = s * (v00 * v11)
        out[i, 4] = s * (v00 * v12)
        out[i, 5] = s * (v00 * v22)
        out[i, 6] = s * (v01 * v11)
        out[i, 7] = s * (v01 * v12)
        out[i, 8] = s * (v01 * v22)
        out[i, 9] = s * (v02 * v22)
        out[i, 10] = s * (v11 * v11)
        out[i, 11] = s * (v11 * v12)
        out[i, 12] = s * (v11 * v22)
        out[i, 13] = s * (v12 * v22)
        out[i, 14] = s * (v22 * v22)

    @cuda.jit
    def hota_6o3d_sym_eval(out, scale, points):
        i = cuda.grid(1)
        if i >= points.shape[0]:
            return

        x = points[i, 0]
        y = points[i, 1]
        z = points[i, 2]
        s = scale[i]

        v00 = x * x
        v01 = x * y
        v02 = x * z
        v11 = y * y
        v12 = y * z
        v22 = z * z

        out[i, 0] = s * (v00 * v00 * v00)
        out[i, 1] = s * (v00 * v00 * v01)
        out[i, 2] = s * (v00 * v00 * v02)

        out[i, 3] = s * (v00 * v00 * v11)
        out[i, 4] = s * (v00 * v00 * v12)
        out[i, 5] = s * (v00 * v00 * v22)

        out[i, 6] = s * (v00 * v01 * v11)
        out[i, 7] = s * (v00 * v01 * v12)
        out[i, 8] = s * (v00 * v01 * v22)

        out[i, 9] = s * (v00 * v02 * v22)
        out[i, 10] = s * (v00 * v11 * v11)
        out[i, 11] = s * (v00 * v11 * v12)

        out[i, 12] = s * (v00 * v11 * v22)
        out[i, 13] = s * (v00 * v12 * v22)
        out[i, 14] = s * (v00 * v22 * v22)

        out[i, 15] = s * (v01 * v11 * v11)
        out[i, 16] = s * (v01 * v11 * v12)
        out[i, 17] = s * (v01 * v11 * v22)

        out[i, 18] = s * (v01 * v12 * v22)
        out[i, 19] = s * (v01 * v22 * v22)
        out[i, 20] = s * (v02 * v22 * v22)

        out[i, 21] = s * (v11 * v11 * v11)
        out[i, 22] = s * (v11 * v11 * v12)
        out[i, 23] = s * (v11 * v11 * v22)

        out[i, 24] = s * (v11 * v12 * v22)
        out[i, 25] = s * (v11 * v22 * v22)
        out[i, 26] = s * (v12 * v22 * v22)

        out[i, 27] = s * (v22 * v22 * v22)

    _KERNELS = (hota_4o3d_sym_eval, hota_6o3d_sym_eval)
    return _KERNELS


@torch.no_grad()
def hota_sym_eval(points: torch.Tensor, scale: torch.Tensor, order: int) -> torch.Tensor:
    """Evaluate the reduced symmetric tensor basis for order 4/6.

    Matches the legacy Cython `bonndit.utilc.hota.{hota_4o3d_sym_eval,hota_6o3d_sym_eval}`:
    output is the coefficient vector in *reduced* (counted-index) ordering.

    Args:
        points: CUDA tensor [N,3]
        scale: CUDA tensor [N] or [N,1] (typically lambda)
        order: 4 or 6

    Returns:
        CUDA tensor [N,15] (order=4) or [N,28] (order=6)
    """

    _require_cuda_floating(points, "points")
    _require_cuda_floating(scale, "scale")

    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"points must have shape [N,3], got {tuple(points.shape)}")

    if order not in (4, 6):
        raise ValueError("order must be 4 or 6")

    if scale.ndim == 2 and scale.shape[1] == 1:
        scale = scale[:, 0]
    if scale.ndim != 1 or scale.shape[0] != points.shape[0]:
        raise ValueError(f"scale must have shape [N] (or [N,1]), got {tuple(scale.shape)}")

    # Ensure contiguous (Numba prefers contiguous device arrays).
    points_c = points.contiguous()
    scale_c = scale.contiguous()

    out_dim = 15 if order == 4 else 28
    out = torch.empty((points_c.shape[0], out_dim), device=points_c.device, dtype=points_c.dtype)

    cuda = _get_numba_cuda()
    k4, k6 = _get_kernels()

    n_points = points_c.shape[0]
    threads = 256
    blocks = (n_points + threads - 1) // threads

    nb_out = _torch_to_numba_device_array(cuda, out)
    nb_scale = _torch_to_numba_device_array(cuda, scale_c)
    nb_points = _torch_to_numba_device_array(cuda, points_c)

    if order == 4:
        k4[blocks, threads](nb_out, nb_scale, nb_points)
    else:
        k6[blocks, threads](nb_out, nb_scale, nb_points)

    return out
