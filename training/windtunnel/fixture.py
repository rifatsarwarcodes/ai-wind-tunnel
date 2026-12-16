"""Writes the reference case that keeps the browser runtime identical to PyTorch.

`uv run python -m windtunnel.fixture ../packages/surrogate/test/fixture.safetensors`
"""

from __future__ import annotations

import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
import torch

from windtunnel.data import Batch, transform
from windtunnel.export import save, weights
from windtunnel.model import Config, Surrogate

CELL_REYNOLDS = 6.5
AREA = 80.0


def blob(nx: int, ny: int, nz: int) -> torch.Tensor:
    """An off-centre, tilted ellipsoid: no symmetry that could hide an axis mix-up."""
    z, y, x = torch.meshgrid(
        *(torch.arange(n, dtype=torch.float32) + 0.5 for n in (nz, ny, nx)), indexing="ij"
    )
    x, y, z = x - 0.35 * nx, y - 0.4 * ny, z - 0.55 * nz
    x, y = 0.9 * x + 0.436 * y, -0.436 * x + 0.9 * y
    return (torch.sqrt((x / 8) ** 2 + (y / 5) ** 2 + (z / 3) ** 2) - 1) * 3.5


def predict(model: Surrogate, sdf: torch.Tensor, flip_y: bool, flip_z: bool, swap: bool):
    """Predicts in a mirrored or turned tunnel and maps the answer back to the original one."""
    ones = torch.ones(1, 3)
    batch = Batch(sdf, torch.zeros(1, 4, *sdf.shape[2:]), *(torch.zeros(1),) * 2, ones)
    view = transform(batch, flip_y, flip_z, swap)
    fields, force = model(view.sdf, torch.tensor([CELL_REYNOLDS]), torch.tensor([AREA]))
    if swap:
        fields = fields.transpose(-2, -3)[:, [0, 2, 1, 3, 4, 5]]
        force = force[:, [0, 2, 1, 3, 5, 4]]
    for flip, axis, channel in ((flip_y, -2, 1), (flip_z, -3, 2)):
        if flip:
            fields = fields.flip(axis)
            fields[:, channel] *= -1
            force[:, channel] *= -1
    return fields[0], force[0]


def main() -> None:
    torch.manual_seed(7)
    model = Surrogate(Config((8, 12, 16, 16), (1, 1, 1), 1, (1, 1, 1), 8)).eval()
    with torch.no_grad():
        for p in model.parameters():
            if p.abs().max() == 0:
                p.normal_(std=0.05)
            p.copy_(p.half().float())  # the runtime loads half precision
        sdf = blob(64, 32, 32)[None, None]
        outputs: dict[str, np.ndarray] = {"sdf": sdf[0, 0].numpy()}
        views = [predict(model, sdf, *flags) for flags in product((False, True), repeat=3)]
    outputs["fields"], outputs["force"] = (v.numpy() for v in views[0])
    stacked = torch.stack([fields for fields, _ in views])
    outputs["mean.flow"] = stacked[:, :4].mean(0).numpy()
    outputs["mean.expected"] = stacked[:, 4:].clamp(-8, 3).exp().mean(0).numpy()
    outputs["mean.spread"] = stacked[:, :3].var(0, correction=0).sum(0, keepdim=True).sqrt().numpy()
    outputs["mean.force"] = torch.stack([force for _, force in views]).mean(0).numpy()
    path = Path(sys.argv[1])
    path.parent.mkdir(parents=True, exist_ok=True)
    tensors = weights(model) | {k: v.astype(np.float32) for k, v in outputs.items()}
    # Every seventh cell is plenty to catch a mistake and keeps the file small.
    for name in ("fields", "mean.flow", "mean.expected", "mean.spread"):
        tensors[name] = tensors[name].reshape(len(tensors[name]), -1)[:, ::7]
    save(path, tensors, {"config": json.dumps(model.metadata()), "dims": "[64,32,32]"})


if __name__ == "__main__":
    main()
