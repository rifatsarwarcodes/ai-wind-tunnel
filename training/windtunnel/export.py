"""Writes the averaged weights as half-precision safetensors for the browser runtime."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from windtunnel.model import Surrogate


def save(path: Path, tensors: dict[str, np.ndarray], metadata: dict[str, str]) -> None:
    header: dict = {"__metadata__": metadata}
    offset = 0
    names = {"float16": "F16", "float32": "F32"}
    for name, value in tensors.items():
        end = offset + value.nbytes
        kind = names[value.dtype.name]
        header[name] = {"dtype": kind, "shape": list(value.shape), "data_offsets": [offset, end]}
        offset = end
    text = json.dumps(header, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)
    with path.open("wb") as f:
        f.write(len(text).to_bytes(8, "little"))
        f.write(text)
        for value in tensors.values():
            f.write(value.tobytes())


def weights(model: Surrogate, dtype: type = np.float16) -> dict[str, np.ndarray]:
    return {k: v.detach().cpu().numpy().astype(dtype) for k, v in model.state_dict().items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu")
    model = Surrogate()
    model.load_state_dict(state["average"])
    metadata = {
        "config": json.dumps(model.metadata()),
        "steps": str(state["step"]),
        "held_out": json.dumps(state["held_out"]),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save(args.out, weights(model), metadata)
    print(f"{args.out}: {args.out.stat().st_size / 1e6:.1f} MB, step {state['step']}")


if __name__ == "__main__":
    main()
