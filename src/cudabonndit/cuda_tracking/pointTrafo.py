
import torch as T

class Trafo:
    def __init__(self, affine) -> None:
        a = T.as_tensor(affine, dtype=T.float32)
        if a.ndim != 2 or a.shape[0] != 4 or a.shape[1] != 4:
            raise ValueError("affine must be shape [4, 4]")
        self.affine = T.linalg.inv(a).to("cuda")

    def __call__(self, position):
        pos = T.as_tensor(position, dtype=T.float32, device="cuda")
        if pos.shape[-1] != 4:
            raise ValueError("position must have shape [..., 4] (homogeneous coordinates)")
        pos = pos.clone()
        pos[..., 3] = 1.0
        out = (self.affine @ pos.T).T
        return out[..., :3]