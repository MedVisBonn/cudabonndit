"""Tests of cudabonndit.deepreg (TOM / DeepReg tracking). Parity with bonndit itself: validation/."""

import itertools

import numpy as np
import pytest

numba = pytest.importorskip("numba")

from cudabonndit.deepreg import TrackingData, assemble, build, track, track_halves  # noqa: E402

K = build(numba.njit, np.dtype("float64"))


def full_tensor(a):
    """Order-4 symmetric 3x3x3x3 tensor from bonndit's 15 unique entries (hota order)."""
    keys = list(itertools.combinations_with_replacement(range(3), 4))
    T = np.zeros((3,) * 4)
    for value, key in zip(a, keys):
        for perm in set(itertools.permutations(key)):
            T[perm] = value
    return T


def test_tensor_forms_match_dense_tensor():
    rng = np.random.default_rng(0)
    for _ in range(20):
        a = rng.normal(size=15)
        v = rng.normal(size=3)
        v /= np.linalg.norm(v)
        T = full_tensor(a)
        assert np.isclose(K["s_form"](a, *v), np.einsum("ijkl,i,j,k,l", T, v, v, v, v))
        out = np.zeros(3)
        K["v_form"](a, *v, out)
        assert np.allclose(out, np.einsum("ijkl,j,k,l->i", T, v, v, v))
        e = np.zeros(15)
        K["sym_eval"](e, 0, 2.0, *v)                     # s v^(x4): its s_form at v is s
        assert np.isclose(K["s_form"](e, *v), 2.0)
        assert np.isclose(K["sym_norm"](e), 2.0)          # |s v^(x4)| = s for unit v


def test_assemble_reverses_half0_and_subsamples():
    paths = np.zeros((1, 2, 10, 3))
    paths[0, 0, :4, 0] = [0, -1, -2, -3]                 # half 0: seed, then backwards
    paths[0, 1, :5, 0] = [0, 1, 2, 3, 4]                 # half 1: seed, forwards
    counts = np.array([[4, 5]])
    (sl,) = assemble(paths, counts, sw_save=2)
    # full: -3 -2 -1 0 1 2 3 4 -> every 2nd from the start + the last
    assert np.allclose(sl[:, 0], [-3, -1, 1, 3, 4])
    assert assemble(paths, np.array([[2, 3]]), sw_save=2) == []   # <= 5 points: dropped


def straight_fibre(shape=(40, 12, 12)):
    """Single fibre along x everywhere: fODF, TOM, rank field and WM on a 1 mm grid."""
    t = np.zeros(15)
    K["sym_eval"](t, 0, 1.0, 1.0, 0.0, 0.0)
    fodf = np.zeros((*shape, 16))
    fodf[..., 0] = 1
    fodf[..., 1:] = t
    tom = np.zeros((*shape, 3))
    tom[..., 0] = 1
    tom[::2, ..., 0] = -1                                # alternating signs: sign-ambiguous interpolation needed
    rank = np.zeros((*shape, 2, 4))                      # rank 2: (lambda, direction) per term
    rank[..., 0, 0], rank[..., 0, 1] = 1, 1             # term 0 along x
    rank[..., 1, 0], rank[..., 1, 2] = 0.05, 1          # weak term 1 along y
    wm = np.ones(shape)
    return TrackingData(fodf=fodf, tom=tom, rank=rank, wm=wm, affine_vf=np.eye(4), affine_wm=np.eye(4))


@pytest.mark.parametrize("mode", ["tom", "deepreg", "ukf"])
def test_straight_fibre_gives_straight_streamlines(mode):
    data = straight_fibre()
    seeds = np.array([[20.2, 6.1, 5.9], [15.3, 5.5, 6.4]])
    sl = track(data, seeds, mode=mode, device="cpu", dtype=np.float64)
    assert len(sl) == 2
    for s in sl:
        # no drift off the x axis (DeepReg / UKF follow a fitted / filtered direction: small residual)
        assert np.ptp(s[:, 1]) < 1e-2 and np.ptp(s[:, 2]) < 1e-2
        assert np.ptp(s[:, 0]) > 30                                     # runs (almost) through the volume


def test_cpu_and_gpu_agree():
    cuda = pytest.importorskip("numba.cuda")
    if not cuda.is_available():
        pytest.skip("no CUDA device")
    data = straight_fibre()
    rng = np.random.default_rng(1)
    seeds = rng.uniform([5, 3, 3], [35, 9, 9], size=(64, 3))
    for mode in ("tom", "deepreg", "ukf"):
        a = track_halves(data, seeds, mode=mode, device="cpu", dtype=np.float64)
        b = track_halves(data, seeds, mode=mode, device="cuda", dtype=np.float64)
        assert np.array_equal(a[1], b[1])
        assert np.allclose(a[0], b[0], atol=1e-9)
