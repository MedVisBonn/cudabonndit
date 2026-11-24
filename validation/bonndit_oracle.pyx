# cython: language_level=3, boundscheck=False, wraparound=False
"""Step-level access to BONNDIT's DeepReg / TomReg (bonndit.tracking.interpolation) for validating the
cudabonndit port: calls the compiled interpolate() / main_dir() and exposes the internal state that the
compiled classes keep private (next_dir, low_rank, ref_dir). Build: validation/build_oracle.sh (hemitracts env).
"""
import numpy as np
from bonndit.tracking.interpolation cimport Interpolation, DeepReg


def interpolate(Interpolation interp, double[:] point, double[:] old_dir, int restart):
    """One BONNDIT step: (info, next_dir copy)."""
    cdef int info = interp.interpolate(point, old_dir, restart)
    return info, np.asarray(interp.next_dir).copy()


def main_dir(Interpolation interp, double[:] point):
    """BONNDIT's seed direction (rank-2 field, nearest voxel, scaled by lambda^0.25): (ok, direction)."""
    cdef bint ok = interp.main_dir(point)
    return bool(ok), np.asarray(interp.next_dir).copy()


def get_low_rank(DeepReg d):
    return np.asarray(d.low_rank).copy()


def set_low_rank(DeepReg d, double[:] values):
    cdef int i
    for i in range(12):
        d.low_rank[i] = values[i]


def get_ref_dir(DeepReg d):
    return np.asarray(d.ref_dir).copy()


from bonndit.tracking.interpolation cimport UKF
from bonndit.tracking.alignedDirection cimport Probabilities


def ukf_get_state(UKF u):
    """(mean, P) of BONNDIT's UKF (state per tensor: direction x, y, z, lambda)."""
    return np.asarray(u.mean).copy(), np.asarray(u.P).copy()


def ukf_set_state(UKF u, double[:] mean, double[:, :] P):
    cdef int i, j
    for i in range(mean.shape[0]):
        u.mean[i] = mean[i]
        for j in range(mean.shape[0]):
            u.P[i, j] = P[i, j]


def selector_state(Interpolation interp):
    """(probability (normalised by random_choice if non-zero), test_vectors) of the direction selector."""
    cdef Probabilities p = interp.prob
    return np.asarray(p.probability).copy(), np.asarray(p.test_vectors).copy()
