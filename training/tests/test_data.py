from pathlib import Path

import numpy as np
import torch

from windtunnel.data import STEPS, Batch, collate, read_case, transform

SAMPLE = Path(__file__).parent / "sample.flow"


def test_reads_files_written_by_the_simulator():
    """The formulas repeat `sample()` in apps/cli/test/cli.test.ts."""
    case = read_case(SAMPLE)
    z, y, x = np.meshgrid(np.arange(4), np.arange(6), np.arange(8), indexing="ij")
    values = case.values * np.array(STEPS).reshape(5, 1, 1, 1)
    np.testing.assert_allclose(values[0], x - 3.5 + 0.25 * y)
    np.testing.assert_allclose(values[1], 1 - 0.125 * x)
    np.testing.assert_allclose(values[2], 0.25 * y)
    np.testing.assert_allclose(values[3], -0.5 * z)
    np.testing.assert_allclose(values[4], x * 0.5 - 2)
    assert case.cell_reynolds == 5.0
    assert case.coefficients == (1.5, -0.25, 0.5)


def random_batch() -> Batch:
    g = torch.Generator().manual_seed(0)
    cube = torch.randn(2, 5, 8, 8, 16, generator=g)
    ones = torch.ones(2)
    return Batch(cube[:, :1], cube[:, 1:], ones, ones, torch.randn(2, 3, generator=g))


def test_mirrors_undo_themselves():
    batch = random_batch()
    for flags in ((True, False, False), (False, True, False), (False, False, True)):
        twice = transform(transform(batch, *flags), *flags)
        assert torch.equal(twice.sdf, batch.sdf)
        assert torch.equal(twice.flow, batch.flow)
        assert torch.equal(twice.coefficients, batch.coefficients)


def test_symmetries_turn_vectors_with_the_field():
    """Divergence is a scalar, so transforming the flow must transform its divergence alike."""

    def divergence(flow: torch.Tensor) -> torch.Tensor:
        # periodic differences keep the test free of boundary cases
        return sum(
            flow[:, c].roll(-1, axis) - flow[:, c].roll(1, axis)
            for c, axis in ((0, -1), (1, -2), (2, -3))
        )

    batch = random_batch()
    flags = (True, False, True)
    turned = transform(batch, *flags)
    scalar = Batch(
        divergence(batch.flow)[:, None], batch.flow, *(torch.ones(2),) * 2, torch.ones(2, 3)
    )
    expected = transform(scalar, *flags).sdf[:, 0]
    torch.testing.assert_close(divergence(turned.flow), expected)


def test_collate_restores_units():
    batch = collate([read_case(SAMPLE)] * 2, "cpu")
    assert batch.sdf.shape == (2, 1, 4, 6, 8)
    assert batch.flow[0, 0, 0, 0, 0] == 1
