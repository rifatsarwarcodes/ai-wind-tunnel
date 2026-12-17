"""Trains the surrogate: `uv run python -m windtunnel.train --out ../runs/a`."""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import torch
from torch import Tensor, nn

from windtunnel.data import Batch, batches, collate, read_case, transform
from windtunnel.model import Surrogate

HOLD_OUT = 24
"""Training cases kept aside to watch for over-fitting. Calibration and test are never touched."""


def flow_weights(sdf: Tensor) -> Tensor:
    """Fluid cells only, with more weight near the surface where gradients and forces live."""
    weights = (sdf > 0) * (1 + 4 * torch.exp(-sdf.clamp(min=0) / 4))
    return weights / weights.sum((1, 2, 3, 4), keepdim=True)


def loss_terms(model: nn.Module, batch: Batch) -> dict[str, Tensor]:
    with torch.autocast("cuda", torch.float16, enabled=batch.sdf.is_cuda):
        fields, force = model(batch.sdf, batch.cell_reynolds, batch.area)
    target = batch.flow.clone()
    target[:, 0] -= 1
    weights = flow_weights(batch.sdf)
    error = fields[:, :4] - target
    velocity = torch.sqrt(error[:, :3].square().sum(1, keepdim=True) + 1e-8)
    pressure = torch.sqrt(error[:, 3:].square() + 1e-8)

    # Differences between neighbouring cells decide shear, separation and how streamlines bend.
    slope = torch.zeros((), device=error.device)
    for axis in (2, 3, 4):
        n = error.shape[axis] - 1
        pair = weights.narrow(axis, 0, n) * (batch.sdf.narrow(axis, 1, n) > 0)
        slope = slope + (pair * error.diff(dim=axis).abs().sum(1, keepdim=True)).sum()

    # Expected error is fitted to the detached error, so it can never excuse a worse prediction.
    doubt = torch.zeros((), device=error.device)
    for scale, miss in ((fields[:, 4:5], velocity), (fields[:, 5:6], pressure)):
        scale = scale.clamp(-8, 3)
        doubt = doubt + (weights * (scale + miss.detach() * torch.exp(-scale))).sum()

    goal = batch.coefficients.clone()
    goal[:, 0] = goal[:, 0].log()
    miss = (force[:, :3] - goal).abs()
    spread = force[:, 3:].clamp(-6, 2)
    n = len(goal)
    return {
        "velocity": (weights * velocity).sum() / n,
        "pressure": (weights * pressure).sum() / n,
        "slope": slope / n,
        "force": miss.mean(),
        "doubt": 0.05 * (doubt / n + (spread + miss.detach() * torch.exp(-spread)).mean()),
    }


@torch.no_grad()
def evaluate(model: Surrogate, batch_list: list[Batch]) -> dict[str, float]:
    model.eval()
    totals = {"velocity": 0.0, "pressure": 0.0, "drag": 0.0}
    for batch in batch_list:
        fields, force = model(batch.sdf, batch.cell_reynolds, batch.area)
        fluid = (batch.sdf > 0).float()
        target = batch.flow.clone()
        target[:, 0] -= 1
        error = (fields[:, :4] - target) * fluid
        count = fluid.sum((1, 2, 3, 4))
        totals["velocity"] += (error[:, :3].square().sum((1, 2, 3, 4)) / count).sqrt().sum().item()
        totals["pressure"] += (error[:, 3].square().sum((1, 2, 3)) / count).sqrt().sum().item()
        ratio = force[:, 0].exp() / batch.coefficients[:, 0]
        totals["drag"] += (ratio - 1).abs().sum().item()
    cases = sum(len(b.area) for b in batch_list)
    model.train()
    return {k: v / cases for k, v in totals.items()}


def schedule(step: int, total: int, warmup: int = 300) -> float:
    if step < warmup:
        return (step + 1) / warmup
    return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, nargs="+", default=[Path("../data/train")])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=12000)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = (
        "mps"
        if torch.backends.mps.is_available()
        else "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )
    paths = sorted((p for d in args.data for p in d.rglob("*.flow")), key=lambda p: p.name)
    if any(not p.name.startswith("train-") for p in paths):
        raise SystemExit("Only training cases may be used for training")
    held = [read_case(p) for p in paths[:HOLD_OUT]]
    held_batches = [collate(held[i : i + 4], device) for i in range(0, HOLD_OUT, 4)]
    feed = batches(paths[HOLD_OUT:], args.batch, device, args.seed)

    model = Surrogate().to(device)
    average = copy.deepcopy(model).requires_grad_(False)
    decay = [p for p in model.parameters() if p.ndim > 1]
    plain = [p for p in model.parameters() if p.ndim <= 1]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.02}, {"params": plain, "weight_decay": 0.0}],
        lr=args.lr,
        betas=(0.9, 0.98),
    )
    run = Run(model, average, optimizer, args.steps, args.out / "state.pt")
    run.resume()
    count = sum(p.numel() for p in model.parameters())
    print(f"{device}: {count / 1e6:.2f}M parameters, {len(paths) - HOLD_OUT} cases", flush=True)

    parallel = nn.DataParallel(model) if torch.cuda.device_count() > 1 else model
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    clock = time.time()
    flips = torch.Generator().manual_seed(args.seed + run.step)
    while run.step < args.steps:
        batch = next(feed)
        batch = transform(batch, *(bool(b) for b in torch.randint(2, (3,), generator=flips)))
        terms = loss_terms(parallel, batch)
        loss = sum(terms.values())
        run.set_rate()
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        with torch.no_grad():
            rate = min(0.999, (run.step + 1) / (run.step + 10))
            torch._foreach_lerp_(list(average.parameters()), list(model.parameters()), 1 - rate)
        run.step += 1
        if run.step % 50 == 0:
            shown = {k: round(v.item(), 4) for k, v in terms.items()}
            pace = (time.time() - clock) / 50
            clock = time.time()
            print(json.dumps({"step": run.step, "seconds": round(pace, 3), **shown}), flush=True)
            if not math.isfinite(loss.item()):
                run.roll_back()
                scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
                continue
        if run.step % 500 == 0 or run.step == args.steps:
            scores = {k: round(v, 4) for k, v in evaluate(average, held_batches).items()}
            print(json.dumps({"step": run.step, "held_out": scores}), flush=True)
            run.save(scores)
            clock = time.time()


class Run:
    """Progress that survives interruption and divergence."""

    def __init__(
        self,
        model: Surrogate,
        average: Surrogate,
        optimizer: torch.optim.Optimizer,
        steps: int,
        path: Path,
    ):
        self.parts = {"model": model, "average": average, "optimizer": optimizer}
        self.optimizer = optimizer
        self.base = optimizer.param_groups[0]["lr"]
        self.steps = steps
        self.path = path
        self.step = 0
        self.gentleness = 1.0
        """Multiplies the learning rate; halved by every divergence."""
        path.parent.mkdir(parents=True, exist_ok=True)

    @property
    def earlier(self) -> Path:
        return self.path.with_name("earlier.pt")

    def set_rate(self) -> None:
        for group in self.optimizer.param_groups:
            group["lr"] = self.base * self.gentleness * schedule(self.step, self.steps)

    def resume(self) -> None:
        if self.path.exists():
            self._load(self.path)

    def save(self, scores: dict[str, float]) -> None:
        if self.path.exists():
            self.path.replace(self.earlier)
        parts = {name: part.state_dict() for name, part in self.parts.items()}
        state = {**parts, "step": self.step, "gentleness": self.gentleness, "held_out": scores}
        torch.save(state, self.path.with_suffix(".part"))
        self.path.with_suffix(".part").rename(self.path)

    def roll_back(self) -> None:
        """Returns to the checkpoint before the last one, which may already be affected."""
        failed, gentleness = self.step, self.gentleness / 2
        source = self.earlier if self.earlier.exists() else self.path
        if gentleness < 0.1 or not source.exists():
            raise SystemExit(f"Training diverged at step {failed} and could not be rescued")
        self._load(source)
        self.gentleness = gentleness
        note = {"diverged": failed, "back_to": self.step, "learning_rate_factor": gentleness}
        print(json.dumps(note), flush=True)

    def _load(self, path: Path) -> None:
        state = torch.load(path, map_location="cpu")
        for name, part in self.parts.items():
            part.load_state_dict(state[name])
        self.step = state["step"]
        self.gentleness = state["gentleness"]


if __name__ == "__main__":
    main()
