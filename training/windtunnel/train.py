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
    plan = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: schedule(s, args.steps))
    args.out.mkdir(parents=True, exist_ok=True)
    checkpoint = args.out / "state.pt"
    start = 0
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location=device)
        model.load_state_dict(state["model"])
        average.load_state_dict(state["average"])
        optimizer.load_state_dict(state["optimizer"])
        plan.load_state_dict(state["plan"])
        start = state["step"]
    count = sum(p.numel() for p in model.parameters())
    print(f"{device}: {count / 1e6:.2f}M parameters, {len(paths) - HOLD_OUT} cases", flush=True)

    parallel = nn.DataParallel(model) if torch.cuda.device_count() > 1 else model
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    clock = time.time()
    flips = torch.Generator().manual_seed(args.seed + start)
    for step in range(start, args.steps):
        batch = next(feed)
        batch = transform(batch, *(bool(b) for b in torch.randint(2, (3,), generator=flips)))
        terms = loss_terms(parallel, batch)
        loss = sum(terms.values())
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        plan.step()
        with torch.no_grad():
            rate = min(0.999, (step + 1) / (step + 10))
            torch._foreach_lerp_(list(average.parameters()), list(model.parameters()), 1 - rate)
        done = step + 1
        if done % 50 == 0:
            shown = {k: round(v.item(), 4) for k, v in terms.items()}
            pace = (time.time() - clock) / 50
            clock = time.time()
            print(json.dumps({"step": done, "seconds": round(pace, 3), **shown}), flush=True)
        if done % 500 == 0 or done == args.steps:
            scores = {k: round(v, 4) for k, v in evaluate(average, held_batches).items()}
            print(json.dumps({"step": done, "held_out": scores}), flush=True)
            state = {
                "model": model.state_dict(),
                "average": average.state_dict(),
                "optimizer": optimizer.state_dict(),
                "plan": plan.state_dict(),
                "step": done,
                "held_out": scores,
            }
            torch.save(state, checkpoint.with_suffix(".part"))
            checkpoint.with_suffix(".part").rename(checkpoint)
            clock = time.time()


if __name__ == "__main__":
    main()
