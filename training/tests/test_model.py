import json

import torch

from windtunnel.export import save, weights
from windtunnel.model import Config, Surrogate, encode, shuffle, unshuffle

TINY = Config((8, 12, 16, 16), (1, 1, 1), 1, (1, 1, 1), 8)


def test_packing_cells_into_channels_is_lossless():
    x = torch.randn(2, 3, 4, 6, 8)
    assert torch.equal(shuffle(unshuffle(x)), x)


def test_shadow_looks_upstream_only():
    sdf = torch.full((1, 1, 2, 2, 8), 20.0)
    sdf[..., 4] = -1
    upstream, downstream = encode(sdf)[0, 16, 0, 0], encode(sdf)[0, 17, 0, 0]
    assert upstream[0] > upstream[3]  # the body casts its shadow downstream
    assert downstream[0] < downstream[3]


def test_starts_from_undisturbed_flow():
    """Before training the network predicts plain inflow, the safest guess there is."""
    model = Surrogate(TINY)
    fields, force = model(
        torch.full((1, 1, 32, 32, 64), 9.0), torch.tensor([5.0]), torch.tensor([90.0])
    )
    assert fields.shape == (1, 6, 32, 32, 64)
    assert force.shape == (1, 6)
    assert fields[:, :4].abs().max() == 0


def test_exported_file_is_readable_safetensors(tmp_path):
    model = Surrogate(TINY)
    path = tmp_path / "model.safetensors"
    save(path, weights(model), {"config": json.dumps(model.metadata())})
    raw = path.read_bytes()
    size = int.from_bytes(raw[:8], "little")
    header = json.loads(raw[8 : 8 + size])
    assert json.loads(header["__metadata__"]["config"])["channels"] == [8, 12, 16, 16]
    last = max(v["data_offsets"][1] for k, v in header.items() if k != "__metadata__")
    assert len(raw) == 8 + size + last
