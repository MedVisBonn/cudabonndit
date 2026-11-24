
import torch
import torch as T
from .ukf_models_torch import fibonacci_sphere, hota_sym_eval, _multiplier, _unit, _as_cuda_f32

class DirectionGetterPeakSearch:
    def __init__(self, fodf_interpolator, samples=1000, order=4):
        self.data = fodf_interpolator
        self.order = order
        self.samples = samples
        
        # Precompute basis for Peak Search
        self.sample_dirs = fibonacci_sphere(samples, device="cuda")
        ones = T.ones((int(samples),), device="cuda", dtype=T.float32)
        p = hota_sym_eval(self.sample_dirs, ones, order)
        multiplier = _multiplier(order, device="cuda")[None, :]
        self.basis = p * multiplier
        # basis: [M, L]
        # value = coeffs @ basis.t()
        
    @T.no_grad()
    def get_directions(self, position):
        # position: [N, 3] or [N,4] depending on implementation. 
        # But DirectionGetterLowRank receives what `Tracking` passes.
        # Tracking passes whatever valid_seeds / position is.
        # Interpolator expects [N, 3] usually or handles homog. 
        # Interpolator in fast_track uses trafo.
        
        # fodfs: [N, L]
        fodfs = self.data(position).to(dtype=T.float32, device='cuda')
        
        # values: [N, M]
        values = fodfs @ self.basis.t()
        
        # Find index of max value for each seed
        # idx: [N]
        # values can be negative? FODF peaks should be positive.
        idx = T.argmax(values, dim=1)
        
        # Retrieve directions
        # dirs: [N, 3]
        dirs = self.sample_dirs[idx]
        
        # DirectionGetterLowRank returns (N, 9) (3 directions).
        # We will return (N, 9) but only fill the first direction.
        # The other 2 can be 0.
        
        output = T.zeros((fodfs.shape[0], 9), dtype=T.float32, device='cuda')
        output[:, 0:3] = dirs
        
        # Mask out where FODF is zero (background)
        output[T.norm(fodfs, dim=-1) == 0] = 0
        
        return output

    @T.no_grad()
    def init_dirs(self, seeds):
        # Implementation identical to get_directions for initial directions
        return self.get_directions(seeds)[:, 0:3]
