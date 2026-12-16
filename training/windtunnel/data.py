"""Reads `.flow` cases written by `pnpm tunnel dataset` (format: apps/cli/src/flow-file.ts)."""

from __future__ import annotations

import json
import queue
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import zstandard

STEPS = (1 / 512, 1 / 2048, 1 / 2048, 1 / 2048, 1 / 1024)
"""Units per quantisation step for sdf, u, v, w, cp."""


@dataclass(frozen=True)
class Case:
    id: str
    family: str
    values: np.ndarray
    """int16 [5, nz, ny, nx]: sdf, u, v, w, cp in quantisation steps."""
    cell_reynolds: float
    """Reynolds number of a single lattice cell; the only fluid property the network sees."""
    area: float
    coefficients: tuple[float, float, float]


def read_header(path: Path) -> dict:
    with path.open("rb") as f:
        if f.read(4) != b"FLOW":
            raise ValueError(f"{path} is not a flow file")
        return json.loads(f.read(int.from_bytes(f.read(4), "little")))


def read_case(path: Path) -> Case:
    raw = path.read_bytes()
    if raw[:4] != b"FLOW":
        raise ValueError(f"{path} is not a flow file")
    size = int.from_bytes(raw[4:8], "little")
    header = json.loads(raw[8 : 8 + size])
    nx, ny, nz = header["dims"]
    planes = np.frombuffer(zstandard.decompress(raw[8 + size :]), np.uint8).reshape(2, -1)
    delta = planes[0].astype(np.uint16) | (planes[1].astype(np.uint16) << 8)
    values = np.cumsum(delta.view(np.int16).reshape(5, nz, ny, nx), axis=-1, dtype=np.int16)
    return Case(
        id=header["id"],
        family=header["family"],
        values=values,
        cell_reynolds=header["reynolds"] / header["length"],
        area=header["area"],
        coefficients=tuple(header["coefficients"]),
    )


@dataclass
class Batch:
    sdf: torch.Tensor
    """[B, 1, nz, ny, nx] in cells."""
    flow: torch.Tensor
    """[B, 4, nz, ny, nx]: velocity over inlet speed, pressure coefficient."""
    cell_reynolds: torch.Tensor
    area: torch.Tensor
    coefficients: torch.Tensor


def collate(cases: list[Case], device: torch.device | str) -> Batch:
    values = torch.from_numpy(np.stack([c.values for c in cases])).to(device).float()
    values *= torch.tensor(STEPS, device=device).view(1, 5, 1, 1, 1)
    column = lambda v: torch.tensor(v, dtype=torch.float32, device=device)  # noqa: E731
    return Batch(
        sdf=values[:, :1],
        flow=values[:, 1:],
        cell_reynolds=column([c.cell_reynolds for c in cases]),
        area=column([c.area for c in cases]),
        coefficients=column([c.coefficients for c in cases]),
    )


def transform(batch: Batch, flip_y: bool, flip_z: bool, swap: bool) -> Batch:
    """Applies one of the eight symmetries of a square tunnel. The physics is exactly invariant."""
    sdf, flow, force = batch.sdf, batch.flow, batch.coefficients
    if flip_y:
        sdf, flow = sdf.flip(-2), flow.flip(-2) * _signs(flow, 1)
        force = force * torch.tensor([1.0, -1.0, 1.0], device=force.device)
    if flip_z:
        sdf, flow = sdf.flip(-3), flow.flip(-3) * _signs(flow, 2)
        force = force * torch.tensor([1.0, 1.0, -1.0], device=force.device)
    if swap:
        sdf = sdf.transpose(-2, -3)
        flow = flow.transpose(-2, -3)[:, [0, 2, 1, 3]]
        force = force[:, [0, 2, 1]]
    return Batch(sdf, flow, batch.cell_reynolds, batch.area, force)


def _signs(flow: torch.Tensor, channel: int) -> torch.Tensor:
    signs = torch.ones(4, device=flow.device)
    signs[channel] = -1
    return signs.view(1, 4, 1, 1, 1)


def batches(
    paths: list[Path], size: int, device: torch.device | str, seed: int, workers: int = 4
) -> Iterator[Batch]:
    """Endless shuffled batches, decoded ahead of time on background threads."""
    ready: queue.Queue[list[Case]] = queue.Queue(maxsize=4)

    def produce() -> None:
        rng = np.random.default_rng(seed)
        with ThreadPoolExecutor(workers) as pool:
            while True:
                order = rng.permutation(len(paths))
                for i in range(0, len(order) - size + 1, size):
                    ready.put(list(pool.map(read_case, [paths[j] for j in order[i : i + size]])))

    threading.Thread(target=produce, daemon=True).start()
    while True:
        yield collate(ready.get(), device)
