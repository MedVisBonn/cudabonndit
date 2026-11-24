from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch


def _require_cuda_tensor(t: torch.Tensor, name: str) -> None:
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
            "Numba CUDA is required for GPU Kalman filter. "
            "Install numba and ensure a CUDA driver is available."
        ) from e


def _torch_to_numba_device_array(cuda, t: torch.Tensor):
    # Prefer DLPack (no extra deps, no copies).
    if hasattr(cuda, "from_dlpack"):
        dlpack_capsule = torch.utils.dlpack.to_dlpack(t)
        return cuda.from_dlpack(dlpack_capsule)

    # Fallback: CUDA array interface (may not be exposed by torch builds).
    if hasattr(t, "__cuda_array_interface__"):
        return cuda.as_cuda_array(t)

    raise RuntimeError(
        "Cannot pass torch CUDA tensor to Numba. "
        "Your Numba/PyTorch combination does not support DLPack interop."
    )


_KERNELS: Optional[Tuple[object, object, object]] = None


def _get_kernels():
    global _KERNELS
    if _KERNELS is not None:
        return _KERNELS

    cuda = _get_numba_cuda()

    @cuda.jit(device=True)
    def _inv3x3(a00, a01, a02, a10, a11, a12, a20, a21, a22, eps):
        c00 = a11 * a22 - a12 * a21
        c01 = -(a10 * a22 - a12 * a20)
        c02 = a10 * a21 - a11 * a20

        c10 = -(a01 * a22 - a02 * a21)
        c11 = a00 * a22 - a02 * a20
        c12 = -(a00 * a21 - a01 * a20)

        c20 = a01 * a12 - a02 * a11
        c21 = -(a00 * a12 - a02 * a10)
        c22 = a00 * a11 - a01 * a10

        det = a00 * c00 + a01 * c01 + a02 * c02
        if det > -eps and det < eps:
            # Add damping on the diagonal in place (caller will have set S = P_pred + rI).
            det = eps if det >= 0 else -eps

        inv_det = 1.0 / det
        # adjugate transpose / det
        return (
            c00 * inv_det,
            c10 * inv_det,
            c20 * inv_det,
            c01 * inv_det,
            c11 * inv_det,
            c21 * inv_det,
            c02 * inv_det,
            c12 * inv_det,
            c22 * inv_det,
        )

    @cuda.jit(device=True)
    def _normalize3(x0, x1, x2, eps):
        nrm = (x0 * x0 + x1 * x1 + x2 * x2) ** 0.5
        if nrm > eps:
            invn = 1.0 / nrm
            return x0 * invn, x1 * invn, x2 * invn
        return x0, x1, x2

    @cuda.jit(device=True)
    def _chol3x3(p00, p01, p02, p10, p11, p12, p20, p21, p22, eps):
        # Cholesky for symmetric 3x3, returns lower-triangular L.
        # Add small diagonal jitter implicitly via eps clamps.
        if p00 < eps:
            p00 = eps
        l00 = p00 ** 0.5
        l10 = p10 / l00
        l20 = p20 / l00

        t11 = p11 - l10 * l10
        if t11 < eps:
            t11 = eps
        l11 = t11 ** 0.5
        l21 = (p21 - l20 * l10) / l11

        t22 = p22 - l20 * l20 - l21 * l21
        if t22 < eps:
            t22 = eps
        l22 = t22 ** 0.5

        # L = [[l00, 0, 0],[l10,l11,0],[l20,l21,l22]]
        return l00, 0.0, 0.0, l10, l11, 0.0, l20, l21, l22

    @cuda.jit
    def kalman_direction_update(means, covs, measurements, valid_mask, q, r, eps):
        i = cuda.grid(1)
        if i >= means.shape[0]:
            return
        if valid_mask is not None and valid_mask[i] == 0:
            return

        # Load state
        x0 = means[i, 0]
        x1 = means[i, 1]
        x2 = means[i, 2]

        z0 = measurements[i, 0]
        z1 = measurements[i, 1]
        z2 = measurements[i, 2]

        # P_pred = P + qI
        p00 = covs[i, 0, 0] + q
        p01 = covs[i, 0, 1]
        p02 = covs[i, 0, 2]
        p10 = covs[i, 1, 0]
        p11 = covs[i, 1, 1] + q
        p12 = covs[i, 1, 2]
        p20 = covs[i, 2, 0]
        p21 = covs[i, 2, 1]
        p22 = covs[i, 2, 2] + q

        # S = P_pred + rI
        s00 = p00 + r
        s01 = p01
        s02 = p02
        s10 = p10
        s11 = p11 + r
        s12 = p12
        s20 = p20
        s21 = p21
        s22 = p22 + r

        inv00, inv01, inv02, inv10, inv11, inv12, inv20, inv21, inv22 = _inv3x3(
            s00, s01, s02, s10, s11, s12, s20, s21, s22, eps
        )

        # K = P_pred @ invS
        k00 = p00 * inv00 + p01 * inv10 + p02 * inv20
        k01 = p00 * inv01 + p01 * inv11 + p02 * inv21
        k02 = p00 * inv02 + p01 * inv12 + p02 * inv22

        k10 = p10 * inv00 + p11 * inv10 + p12 * inv20
        k11 = p10 * inv01 + p11 * inv11 + p12 * inv21
        k12 = p10 * inv02 + p11 * inv12 + p12 * inv22

        k20 = p20 * inv00 + p21 * inv10 + p22 * inv20
        k21 = p20 * inv01 + p21 * inv11 + p22 * inv21
        k22 = p20 * inv02 + p21 * inv12 + p22 * inv22

        # Innovation y = z - x
        y0 = z0 - x0
        y1 = z1 - x1
        y2 = z2 - x2

        # x = x + K y
        x0 = x0 + (k00 * y0 + k01 * y1 + k02 * y2)
        x1 = x1 + (k10 * y0 + k11 * y1 + k12 * y2)
        x2 = x2 + (k20 * y0 + k21 * y1 + k22 * y2)

        # Normalize direction to unit vector
        nrm = (x0 * x0 + x1 * x1 + x2 * x2) ** 0.5
        if nrm > eps:
            invn = 1.0 / nrm
            x0 *= invn
            x1 *= invn
            x2 *= invn

        means[i, 0] = x0
        means[i, 1] = x1
        means[i, 2] = x2

        # P = (I - K) P_pred
        # Since H=I, this is equivalent.
        i00 = 1.0 - k00
        i01 = -k01
        i02 = -k02
        i10 = -k10
        i11 = 1.0 - k11
        i12 = -k12
        i20 = -k20
        i21 = -k21
        i22 = 1.0 - k22

        covs[i, 0, 0] = i00 * p00 + i01 * p10 + i02 * p20
        covs[i, 0, 1] = i00 * p01 + i01 * p11 + i02 * p21
        covs[i, 0, 2] = i00 * p02 + i01 * p12 + i02 * p22

        covs[i, 1, 0] = i10 * p00 + i11 * p10 + i12 * p20
        covs[i, 1, 1] = i10 * p01 + i11 * p11 + i12 * p21
        covs[i, 1, 2] = i10 * p02 + i11 * p12 + i12 * p22

        covs[i, 2, 0] = i20 * p00 + i21 * p10 + i22 * p20
        covs[i, 2, 1] = i20 * p01 + i21 * p11 + i22 * p21
        covs[i, 2, 2] = i20 * p02 + i21 * p12 + i22 * p22

    @cuda.jit
    def ukf_direction_update(means, covs, measurements, valid_mask, q, r, alpha, beta, kappa, eps):
        i = cuda.grid(1)
        if i >= means.shape[0]:
            return
        if valid_mask is not None and valid_mask[i] == 0:
            return

        n = 3.0
        lam = alpha * alpha * (n + kappa) - n
        c = n + lam
        if c < eps:
            c = eps
        inv2c = 1.0 / (2.0 * c)
        w_m0 = lam / c
        w_c0 = w_m0 + (1.0 - alpha * alpha + beta)

        # Load state
        x0 = means[i, 0]
        x1 = means[i, 1]
        x2 = means[i, 2]
        x0, x1, x2 = _normalize3(x0, x1, x2, eps)

        z0 = measurements[i, 0]
        z1 = measurements[i, 1]
        z2 = measurements[i, 2]
        z0, z1, z2 = _normalize3(z0, z1, z2, eps)

        # Current covariance
        p00 = covs[i, 0, 0]
        p01 = covs[i, 0, 1]
        p02 = covs[i, 0, 2]
        p10 = covs[i, 1, 0]
        p11 = covs[i, 1, 1]
        p12 = covs[i, 1, 2]
        p20 = covs[i, 2, 0]
        p21 = covs[i, 2, 1]
        p22 = covs[i, 2, 2]

        # Compute sqrt(c * P) via Cholesky(P)
        l00, _, _, l10, l11, _, l20, l21, l22 = _chol3x3(
            p00, p01, p02, p10, p11, p12, p20, p21, p22, eps
        )
        sc = c ** 0.5
        # columns of sc*L
        s00 = sc * l00
        s10 = sc * l10
        s20 = sc * l20
        s01 = 0.0
        s11 = sc * l11
        s21 = sc * l21
        s02 = 0.0
        s12 = 0.0
        s22 = sc * l22

        # Sigma points (7x3)
        # X0
        X00, X01, X02 = x0, x1, x2
        # X1..X3 = x + col_j, X4..X6 = x - col_j
        X10, X11, X12 = x0 + s00, x1 + s10, x2 + s20
        X20, X21, X22 = x0 + s01, x1 + s11, x2 + s21
        X30, X31, X32 = x0 + s02, x1 + s12, x2 + s22
        X40, X41, X42 = x0 - s00, x1 - s10, x2 - s20
        X50, X51, X52 = x0 - s01, x1 - s11, x2 - s21
        X60, X61, X62 = x0 - s02, x1 - s12, x2 - s22

        # Constrain sigma points to unit sphere (non-linear)
        X00, X01, X02 = _normalize3(X00, X01, X02, eps)
        X10, X11, X12 = _normalize3(X10, X11, X12, eps)
        X20, X21, X22 = _normalize3(X20, X21, X22, eps)
        X30, X31, X32 = _normalize3(X30, X31, X32, eps)
        X40, X41, X42 = _normalize3(X40, X41, X42, eps)
        X50, X51, X52 = _normalize3(X50, X51, X52, eps)
        X60, X61, X62 = _normalize3(X60, X61, X62, eps)

        # Process model f(x): identity
        # Predicted mean
        mx0 = w_m0 * X00
        mx1 = w_m0 * X01
        mx2 = w_m0 * X02
        mx0 += inv2c * (X10 + X20 + X30 + X40 + X50 + X60)
        mx1 += inv2c * (X11 + X21 + X31 + X41 + X51 + X61)
        mx2 += inv2c * (X12 + X22 + X32 + X42 + X52 + X62)
        mx0, mx1, mx2 = _normalize3(mx0, mx1, mx2, eps)

        # Predicted covariance Pxx
        # diff0 = Xi - m
        d00 = X00 - mx0
        d01 = X01 - mx1
        d02 = X02 - mx2
        pxx00 = w_c0 * (d00 * d00)
        pxx01 = w_c0 * (d00 * d01)
        pxx02 = w_c0 * (d00 * d02)
        pxx10 = w_c0 * (d01 * d00)
        pxx11 = w_c0 * (d01 * d01)
        pxx12 = w_c0 * (d01 * d02)
        pxx20 = w_c0 * (d02 * d00)
        pxx21 = w_c0 * (d02 * d01)
        pxx22 = w_c0 * (d02 * d02)

        # For k=1..6
        # k=1
        d10 = X10 - mx0
        d11 = X11 - mx1
        d12 = X12 - mx2
        pxx00 += inv2c * (d10 * d10)
        pxx01 += inv2c * (d10 * d11)
        pxx02 += inv2c * (d10 * d12)
        pxx10 += inv2c * (d11 * d10)
        pxx11 += inv2c * (d11 * d11)
        pxx12 += inv2c * (d11 * d12)
        pxx20 += inv2c * (d12 * d10)
        pxx21 += inv2c * (d12 * d11)
        pxx22 += inv2c * (d12 * d12)
        # k=2
        d20 = X20 - mx0
        d21 = X21 - mx1
        d22 = X22 - mx2
        pxx00 += inv2c * (d20 * d20)
        pxx01 += inv2c * (d20 * d21)
        pxx02 += inv2c * (d20 * d22)
        pxx10 += inv2c * (d21 * d20)
        pxx11 += inv2c * (d21 * d21)
        pxx12 += inv2c * (d21 * d22)
        pxx20 += inv2c * (d22 * d20)
        pxx21 += inv2c * (d22 * d21)
        pxx22 += inv2c * (d22 * d22)
        # k=3
        d30 = X30 - mx0
        d31 = X31 - mx1
        d32 = X32 - mx2
        pxx00 += inv2c * (d30 * d30)
        pxx01 += inv2c * (d30 * d31)
        pxx02 += inv2c * (d30 * d32)
        pxx10 += inv2c * (d31 * d30)
        pxx11 += inv2c * (d31 * d31)
        pxx12 += inv2c * (d31 * d32)
        pxx20 += inv2c * (d32 * d30)
        pxx21 += inv2c * (d32 * d31)
        pxx22 += inv2c * (d32 * d32)
        # k=4
        d40 = X40 - mx0
        d41 = X41 - mx1
        d42 = X42 - mx2
        pxx00 += inv2c * (d40 * d40)
        pxx01 += inv2c * (d40 * d41)
        pxx02 += inv2c * (d40 * d42)
        pxx10 += inv2c * (d41 * d40)
        pxx11 += inv2c * (d41 * d41)
        pxx12 += inv2c * (d41 * d42)
        pxx20 += inv2c * (d42 * d40)
        pxx21 += inv2c * (d42 * d41)
        pxx22 += inv2c * (d42 * d42)
        # k=5
        d50 = X50 - mx0
        d51 = X51 - mx1
        d52 = X52 - mx2
        pxx00 += inv2c * (d50 * d50)
        pxx01 += inv2c * (d50 * d51)
        pxx02 += inv2c * (d50 * d52)
        pxx10 += inv2c * (d51 * d50)
        pxx11 += inv2c * (d51 * d51)
        pxx12 += inv2c * (d51 * d52)
        pxx20 += inv2c * (d52 * d50)
        pxx21 += inv2c * (d52 * d51)
        pxx22 += inv2c * (d52 * d52)
        # k=6
        d60 = X60 - mx0
        d61 = X61 - mx1
        d62 = X62 - mx2
        pxx00 += inv2c * (d60 * d60)
        pxx01 += inv2c * (d60 * d61)
        pxx02 += inv2c * (d60 * d62)
        pxx10 += inv2c * (d61 * d60)
        pxx11 += inv2c * (d61 * d61)
        pxx12 += inv2c * (d61 * d62)
        pxx20 += inv2c * (d62 * d60)
        pxx21 += inv2c * (d62 * d61)
        pxx22 += inv2c * (d62 * d62)

        # Add process noise Q = qI
        pxx00 += q
        pxx11 += q
        pxx22 += q

        # Measurement model h(x): identity (on constrained sphere)
        my0, my1, my2 = mx0, mx1, mx2

        # Measurement covariance S = Pyy + R
        sy00 = pxx00 + r
        sy01 = pxx01
        sy02 = pxx02
        sy10 = pxx10
        sy11 = pxx11 + r
        sy12 = pxx12
        sy20 = pxx20
        sy21 = pxx21
        sy22 = pxx22 + r

        inv00, inv01, inv02, inv10, inv11, inv12, inv20, inv21, inv22 = _inv3x3(
            sy00, sy01, sy02, sy10, sy11, sy12, sy20, sy21, sy22, eps
        )

        # Cross covariance Pxy is Pxx here (same sigma points, identity h)
        k00 = pxx00 * inv00 + pxx01 * inv10 + pxx02 * inv20
        k01 = pxx00 * inv01 + pxx01 * inv11 + pxx02 * inv21
        k02 = pxx00 * inv02 + pxx01 * inv12 + pxx02 * inv22

        k10 = pxx10 * inv00 + pxx11 * inv10 + pxx12 * inv20
        k11 = pxx10 * inv01 + pxx11 * inv11 + pxx12 * inv21
        k12 = pxx10 * inv02 + pxx11 * inv12 + pxx12 * inv22

        k20 = pxx20 * inv00 + pxx21 * inv10 + pxx22 * inv20
        k21 = pxx20 * inv01 + pxx21 * inv11 + pxx22 * inv21
        k22 = pxx20 * inv02 + pxx21 * inv12 + pxx22 * inv22

        # Innovation
        y0 = z0 - my0
        y1 = z1 - my1
        y2 = z2 - my2

        # Update mean
        ux0 = mx0 + (k00 * y0 + k01 * y1 + k02 * y2)
        ux1 = mx1 + (k10 * y0 + k11 * y1 + k12 * y2)
        ux2 = mx2 + (k20 * y0 + k21 * y1 + k22 * y2)
        ux0, ux1, ux2 = _normalize3(ux0, ux1, ux2, eps)
        means[i, 0] = ux0
        means[i, 1] = ux1
        means[i, 2] = ux2

        # Update covariance: P = Pxx - K S K^T
        # Compute A = K S
        a00 = k00 * sy00 + k01 * sy10 + k02 * sy20
        a01 = k00 * sy01 + k01 * sy11 + k02 * sy21
        a02 = k00 * sy02 + k01 * sy12 + k02 * sy22
        a10 = k10 * sy00 + k11 * sy10 + k12 * sy20
        a11 = k10 * sy01 + k11 * sy11 + k12 * sy21
        a12 = k10 * sy02 + k11 * sy12 + k12 * sy22
        a20 = k20 * sy00 + k21 * sy10 + k22 * sy20
        a21 = k20 * sy01 + k21 * sy11 + k22 * sy21
        a22 = k20 * sy02 + k21 * sy12 + k22 * sy22

        # KSKT = A K^T
        c00 = a00 * k00 + a01 * k01 + a02 * k02
        c01 = a00 * k10 + a01 * k11 + a02 * k12
        c02 = a00 * k20 + a01 * k21 + a02 * k22
        c10 = a10 * k00 + a11 * k01 + a12 * k02
        c11 = a10 * k10 + a11 * k11 + a12 * k12
        c12 = a10 * k20 + a11 * k21 + a12 * k22
        c20 = a20 * k00 + a21 * k01 + a22 * k02
        c21 = a20 * k10 + a21 * k11 + a22 * k12
        c22 = a20 * k20 + a21 * k21 + a22 * k22

        covs[i, 0, 0] = pxx00 - c00
        covs[i, 0, 1] = pxx01 - c01
        covs[i, 0, 2] = pxx02 - c02
        covs[i, 1, 0] = pxx10 - c10
        covs[i, 1, 1] = pxx11 - c11
        covs[i, 1, 2] = pxx12 - c12
        covs[i, 2, 0] = pxx20 - c20
        covs[i, 2, 1] = pxx21 - c21
        covs[i, 2, 2] = pxx22 - c22

    _KERNELS = (cuda, kalman_direction_update, ukf_direction_update)
    return _KERNELS


@dataclass
class KalmanDirectionFilter:
    q: float = 1e-4
    r: float = 1e-2
    p0: float = 1e-1
    eps: float = 1e-8

    means: Optional[torch.Tensor] = None
    covs: Optional[torch.Tensor] = None

    def reset(self, initial_dirs: torch.Tensor) -> None:
        _require_cuda_tensor(initial_dirs, "initial_dirs")
        if initial_dirs.ndim != 2 or initial_dirs.shape[1] != 3:
            raise ValueError("initial_dirs must have shape [N, 3]")

        self.means = initial_dirs.detach().contiguous().to(dtype=torch.float32)
        n = self.means.shape[0]
        eye = torch.eye(3, device=self.means.device, dtype=torch.float32).unsqueeze(0)
        self.covs = (eye * float(self.p0)).repeat(n, 1, 1).contiguous()

    def update(self, measurements: torch.Tensor, valid_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.means is None or self.covs is None:
            raise RuntimeError("KalmanDirectionFilter.reset(initial_dirs) must be called before update().")

        _require_cuda_tensor(measurements, "measurements")
        if measurements.shape != self.means.shape:
            raise ValueError(f"measurements must have shape {tuple(self.means.shape)}")

        if valid_mask is not None:
            if not isinstance(valid_mask, torch.Tensor):
                raise TypeError("valid_mask must be a torch.Tensor")
            if valid_mask.device != measurements.device:
                raise ValueError("valid_mask must be on the same device as measurements")
            if valid_mask.dtype not in (torch.uint8, torch.int8, torch.int32, torch.int64, torch.bool):
                raise ValueError("valid_mask must be an integer/bool tensor")
            valid_mask_u8 = valid_mask.to(dtype=torch.uint8).contiguous()
        else:
            valid_mask_u8 = None

        cuda, kernel, _ = _get_kernels()

        means_da = _torch_to_numba_device_array(cuda, self.means)
        covs_da = _torch_to_numba_device_array(cuda, self.covs)
        meas_da = _torch_to_numba_device_array(cuda, measurements.contiguous().to(dtype=torch.float32))
        valid_da = _torch_to_numba_device_array(cuda, valid_mask_u8) if valid_mask_u8 is not None else None

        threads = 256
        blocks = (self.means.shape[0] + threads - 1) // threads
        kernel[blocks, threads](means_da, covs_da, meas_da, valid_da, float(self.q), float(self.r), float(self.eps))

        # Return filtered directions (means) to be used by tracker.
        return self.means


@dataclass
class UKFDirectionFilter:
    q: float = 1e-4
    r: float = 1e-2
    p0: float = 1e-1
    alpha: float = 1e-3
    beta: float = 2.0
    kappa: float = 0.0
    eps: float = 1e-8

    means: Optional[torch.Tensor] = None
    covs: Optional[torch.Tensor] = None

    def reset(self, initial_dirs: torch.Tensor) -> None:
        _require_cuda_tensor(initial_dirs, "initial_dirs")
        if initial_dirs.ndim != 2 or initial_dirs.shape[1] != 3:
            raise ValueError("initial_dirs must have shape [N, 3]")

        self.means = initial_dirs.detach().contiguous().to(dtype=torch.float32)
        n = self.means.shape[0]
        eye = torch.eye(3, device=self.means.device, dtype=torch.float32).unsqueeze(0)
        self.covs = (eye * float(self.p0)).repeat(n, 1, 1).contiguous()

    def update(self, measurements: torch.Tensor, valid_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.means is None or self.covs is None:
            raise RuntimeError("UKFDirectionFilter.reset(initial_dirs) must be called before update().")

        _require_cuda_tensor(measurements, "measurements")
        if measurements.shape != self.means.shape:
            raise ValueError(f"measurements must have shape {tuple(self.means.shape)}")

        if valid_mask is not None:
            if not isinstance(valid_mask, torch.Tensor):
                raise TypeError("valid_mask must be a torch.Tensor")
            if valid_mask.device != measurements.device:
                raise ValueError("valid_mask must be on the same device as measurements")
            if valid_mask.dtype not in (torch.uint8, torch.int8, torch.int32, torch.int64, torch.bool):
                raise ValueError("valid_mask must be an integer/bool tensor")
            valid_mask_u8 = valid_mask.to(dtype=torch.uint8).contiguous()
        else:
            valid_mask_u8 = None

        cuda, _, ukf_kernel = _get_kernels()

        means_da = _torch_to_numba_device_array(cuda, self.means)
        covs_da = _torch_to_numba_device_array(cuda, self.covs)
        meas_da = _torch_to_numba_device_array(cuda, measurements.contiguous().to(dtype=torch.float32))
        valid_da = _torch_to_numba_device_array(cuda, valid_mask_u8) if valid_mask_u8 is not None else None

        threads = 256
        blocks = (self.means.shape[0] + threads - 1) // threads
        ukf_kernel[blocks, threads](
            means_da,
            covs_da,
            meas_da,
            valid_da,
            float(self.q),
            float(self.r),
            float(self.alpha),
            float(self.beta),
            float(self.kappa),
            float(self.eps),
        )

        return self.means
