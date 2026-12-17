"""The surrogate: distance field and speed in, mean flow and expected error out.

Every operation here has a hand-written WebGPU counterpart in packages/surrogate, so the design is
limited to what is both accurate and fast on an ordinary laptop GPU:

* The network works at half resolution. Eight neighbouring cells become channels on the way in and
  are unpacked on the way out, so predictions still have full resolution.
* Reynolds number only changes layer biases. In the browser those are recomputed on the CPU, and
  moving the speed slider costs nothing extra on the GPU.
* Normalisation is per voxel. Nothing needs a global reduction, and the result does not depend on
  how much empty air surrounds the body.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

INPUTS = 20
FIELDS = 6
"""Per cell: u - 1, v, w, cp, log velocity error, log pressure error."""


@dataclass(frozen=True)
class Config:
    channels: tuple[int, ...] = (32, 64, 96, 128)
    encoder: tuple[int, ...] = (1, 1, 2)
    middle: int = 3
    decoder: tuple[int, ...] = (1, 2, 2)
    """Residual blocks per level, finest first."""
    condition: int = 64


def encode(sdf: Tensor) -> Tensor:
    """Turns a full-resolution distance field into the network's half-resolution input."""
    fine = torch.cat([unshuffle((sdf / 4).clamp(-1, 1)), unshuffle(torch.tanh(sdf / 16))], 1)
    # Closest approach to the body looking upstream and downstream along each streamline. Wakes are
    # long-range, and this hands the network the body's "shadow" instead of making it find it.
    upstream = sdf.cummin(-1).values
    downstream = sdf.flip(-1).cummin(-1).values.flip(-1)
    lines = [F.avg_pool3d(torch.tanh(s / 8), 2) for s in (upstream, downstream)]
    b, _, nz, ny, nx = fine.shape
    ramp = lambda n: (torch.arange(n, device=sdf.device) + 0.5) / n  # noqa: E731
    x = ramp(nx).view(1, 1, 1, 1, nx).expand(b, 1, nz, ny, nx)
    wall = lambda n: 1 - (2 * ramp(n) - 1).abs()  # noqa: E731
    walls = torch.minimum(wall(ny).view(1, ny), wall(nz).view(nz, 1))
    walls = walls.view(1, 1, nz, ny, 1).expand(b, 1, nz, ny, nx)
    return torch.cat([fine, *lines, x, walls], 1)


def unshuffle(x: Tensor) -> Tensor:
    """[B, C, 2z, 2y, 2x] -> [B, 8C, z, y, x]; channel = 8c + 4dz + 2dy + dx."""
    b, c, z, y, w = x.shape
    x = x.view(b, c, z // 2, 2, y // 2, 2, w // 2, 2)
    return x.permute(0, 1, 3, 5, 7, 2, 4, 6).reshape(b, c * 8, z // 2, y // 2, w // 2)


def shuffle(x: Tensor) -> Tensor:
    b, c, z, y, w = x.shape
    x = x.view(b, c // 8, 2, 2, 2, z, y, w)
    return x.permute(0, 1, 5, 2, 6, 3, 7, 4).reshape(b, c // 8, z * 2, y * 2, w * 2)


def normalise(x: Tensor) -> Tensor:
    """Scales every voxel's feature vector to unit RMS."""
    x = x.float()  # squares can overflow when training in half precision
    return x * (x.square().mean(1, keepdim=True) + 1e-6).rsqrt()


class Layer(nn.Module):
    """Convolution whose bias depends on speed. `act` adds per-voxel RMS norm, gain and SiLU."""

    def __init__(self, inputs: int, outputs: int, kernel: int, stride: int = 1, act: bool = False):
        super().__init__()
        self.conv = nn.Conv3d(inputs, outputs, kernel, stride, bias=False)
        self.pad = (kernel - 1) // 2 if stride == 1 else 0
        self.gain = nn.Parameter(torch.ones(outputs)) if act else None

    @property
    def outputs(self) -> int:
        return self.conv.out_channels

    def forward(self, x: Tensor, bias: Tensor) -> Tensor:
        if self.pad:
            # Repeating the edge cell is exactly a frictionless wall.
            x = F.pad(x, (self.pad,) * 6, mode="replicate")
        x = self.conv(x) + bias[:, :, None, None, None]
        if self.gain is None:
            return x
        return F.silu(normalise(x) * self.gain.view(1, -1, 1, 1, 1))


class Surrogate(nn.Module):
    def __init__(self, config: Config | None = None):
        super().__init__()
        self.config = config = config or Config()
        c = config.channels
        self.layers = nn.ModuleDict()

        def block(name: str, width: int) -> None:
            self.layers[f"{name}_a"] = Layer(width, width, 3, act=True)
            self.layers[f"{name}_b"] = last = Layer(width, width, 3)
            nn.init.zeros_(last.conv.weight)

        self.layers["stem"] = Layer(INPUTS, c[0], 3)
        for level, count in enumerate(config.encoder):
            for k in range(count):
                block(f"enc{level}_{k}", c[level])
            self.layers[f"down{level}"] = Layer(c[level], c[level + 1], 2, stride=2)
        for k in range(config.middle):
            block(f"mid_{k}", c[-1])
        for level in reversed(range(len(config.decoder))):
            self.layers[f"up{level}"] = Layer(c[level + 1], c[level], 1)
            for k in range(config.decoder[level]):
                block(f"dec{level}_{k}", c[level])
        self.layers["head"] = Layer(c[0], FIELDS * 8, 1)
        nn.init.zeros_(self.layers["head"].conv.weight)

        width = config.condition
        self.condition = nn.Sequential(
            nn.Linear(1, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU()
        )
        self.biases = nn.Linear(width, sum(layer.outputs for layer in self.layers.values()))
        nn.init.zeros_(self.biases.weight)
        nn.init.zeros_(self.biases.bias)
        # log drag coefficient, side and lift coefficients, then a log error for each
        self.force = nn.Sequential(nn.Linear(2 * c[-1] + 2, 128), nn.SiLU(), nn.Linear(128, 6))

    def forward(self, sdf: Tensor, cell_reynolds: Tensor, area: Tensor) -> tuple[Tensor, Tensor]:
        speed = condition(cell_reynolds)
        widths = [layer.outputs for layer in self.layers.values()]
        biases = self.biases(self.condition(speed)).split(widths, 1)
        bias = dict(zip(self.layers.keys(), biases, strict=True))
        run = lambda name, x: self.layers[name](x, bias[name])  # noqa: E731

        def block(name: str, x: Tensor) -> Tensor:
            return x + run(f"{name}_b", run(f"{name}_a", x))

        config = self.config
        x = run("stem", encode(sdf))
        skips = []
        for level, count in enumerate(config.encoder):
            for k in range(count):
                x = block(f"enc{level}_{k}", x)
            skips.append(x)
            x = run(f"down{level}", x)
        for k in range(config.middle):
            x = block(f"mid_{k}", x)
        # The average knows the whole tunnel, the peak knows the small region next to the body.
        # Without the normalisation nothing bounds the peaks, and training eventually diverges.
        scaled = normalise(x)
        pooled = torch.cat([scaled.mean((2, 3, 4)), scaled.amax((2, 3, 4))], 1)
        for level in reversed(range(len(config.decoder))):
            x = F.interpolate(run(f"up{level}", x), scale_factor=2, mode="nearest") + skips[level]
            for k in range(config.decoder[level]):
                x = block(f"dec{level}_{k}", x)
        fields = shuffle(run("head", x))
        force = self.force(torch.cat([pooled, speed, size(area)], 1))
        return fields.float(), force.float()

    def metadata(self) -> dict:
        return asdict(self.config)


def condition(cell_reynolds: Tensor) -> Tensor:
    return (cell_reynolds.log()[:, None] - 1.0) / 1.1


def size(area: Tensor) -> Tensor:
    return (area.log()[:, None] - 5.0) / 0.5
