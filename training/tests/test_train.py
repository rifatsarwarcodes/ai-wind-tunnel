"""Training runs for hours without supervision, so divergence must be survivable."""

import pytest
import torch

from windtunnel.model import Config, Surrogate
from windtunnel.train import Run


def small_run(path):
    torch.manual_seed(0)
    config = Config((4, 4, 4, 4), (1, 1, 1), 1, (1, 1, 1))
    model, average = Surrogate(config), Surrogate(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    return model, Run(model, average, optimizer, 100, path / "state.pt")


def test_divergence_returns_to_the_checkpoint_before_the_last(tmp_path):
    model, run = small_run(tmp_path)
    weight = next(model.parameters())
    for step, value in ((10, 1.0), (20, 2.0)):
        with torch.no_grad():
            weight.fill_(value)
        run.step = step
        run.save({})
    with torch.no_grad():
        weight.fill_(float("nan"))
    run.step = 25
    run.roll_back()
    assert run.step == 10
    assert (weight == 1).all()
    run.set_rate()
    assert run.optimizer.param_groups[0]["lr"] < 0.5 * 1e-3


def test_hopeless_training_stops_instead_of_burning_hours(tmp_path):
    _, run = small_run(tmp_path)
    run.step = 10
    run.save({})
    with pytest.raises(SystemExit, match="diverged"):
        for _ in range(10):
            run.roll_back()


def test_resuming_continues_where_it_stopped(tmp_path):
    model, run = small_run(tmp_path)
    run.step = 30
    run.save({"velocity": 0.1})
    other, resumed = small_run(tmp_path)
    with torch.no_grad():
        next(other.parameters()).zero_()
    resumed.resume()
    assert resumed.step == 30
    assert torch.equal(next(other.parameters()), next(model.parameters()))
