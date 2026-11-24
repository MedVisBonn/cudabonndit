import numpy as np
import torch as T
import torch.nn.functional as F


class Interpolator:
    def __init__(self, data, trafo, method="linear") -> None:
        self.trafo = trafo
        if method not in ("linear", "nearest"):
            raise ValueError("method must be 'linear' or 'nearest'")
        self.method = method

        if isinstance(data, T.Tensor):
            data_np = data.detach().cpu().numpy()
        else:
            data_np = np.asarray(data)

        if data_np.ndim == 3:
            # [X, Y, Z] -> [1, 1, Z, Y, X]
            data_t = T.as_tensor(data_np, dtype=T.float32)
            data_t = data_t.permute(2, 1, 0).unsqueeze(0).unsqueeze(0)
        elif data_np.ndim == 4:
            # [X, Y, Z, C] -> [1, C, Z, Y, X]
            data_t = T.as_tensor(data_np, dtype=T.float32)
            data_t = data_t.permute(3, 2, 1, 0).unsqueeze(0)
        else:
            raise ValueError("data must be 3D (scalar) or 4D (with channels)")

        self.data = data_t.contiguous().to("cuda")
        _, self.channels, self.depth, self.height, self.width = self.data.shape

    def __call__(self, position):
        # position: [N, 4] (homogeneous) -> voxel coords via Trafo -> [N, 3] (x,y,z)
        coords = self.trafo(position)
        if coords.ndim != 2 or coords.shape[1] != 3:
            raise ValueError("trafo(position) must return [N, 3]")

        x = coords[:, 0]
        y = coords[:, 1]
        z = coords[:, 2]

        gx = (x / (self.width - 1)) * 2.0 - 1.0
        gy = (y / (self.height - 1)) * 2.0 - 1.0
        gz = (z / (self.depth - 1)) * 2.0 - 1.0

        grid = T.stack([gx, gy, gz], dim=-1)
        grid = grid.view(1, -1, 1, 1, 3).contiguous()

        mode = "bilinear" if self.method == "linear" else "nearest"
        out = F.grid_sample(
            self.data,
            grid,
            mode=mode,
            padding_mode="zeros",
            align_corners=True,
        )
        return out[0, :, :, 0, 0].transpose(0, 1).contiguous()


class RegularizedInterpolator(Interpolator):
    pass