# AI Wind Tunnel

Drop in a 3D shape and see how air flows around it, at once. The AI shows where it is unsure, a short
simulation checks it, and one click runs the full simulation to settle the question.

**[Try it in your browser](https://rifatsarwarcodes.github.io/ai-wind-tunnel/)**. It needs WebGPU and has been tested in Chrome.

Everything runs in your browser, on your own graphics chip. No server, no upload, no account.

![A car in the tunnel: threads of air bend around it, the drag coefficient reads 2.18 ± 0.01](docs/images/car.jpg)

## Why this one is different

AI models that predict airflow are fast, but they answer just as confidently when they are wrong. Here the
prediction is checked by the same simulation that produced the training data.

1. **Predict.** A neural network draws the whole 3D flow.
2. **Check.** The prediction is loaded into the simulator, which runs for 500 steps. A correct flow stays where
   it is. A wrong one drifts, and the size of the drift says how wrong it was.
3. **Solve.** If you need certainty, the same simulation keeps running until the flow settles.

Error margins are calibrated on solved cases the network never saw. If a shape is unlike any of them, the tool
withdraws its margin and tells you to run the simulation.

You can see the doubt, too: each line of air is a bundle of threads that **frays** where the AI is unsure and
pulls tight again once the simulation has settled it.

![A drone at a steep angle: amber, frayed threads fill the wake and the tool warns that its margins don't hold](docs/images/drone.jpg)

## How well it works

Measured on 480 fully simulated cases that played no part in training or calibration. *Unfamiliar* means whole
kinds of shape the network never saw: drones, aircraft, rings and cups.

| | Familiar shapes | Unfamiliar shapes |
| --- | ---: | ---: |
| Drag error of the first guess, typical | 0.6 % | 8.6 % |
| Drag error after the check, typical | under 0.1 % | 0.3 % |
| Drag error after the check, worst tenth above | 0.2 % | 1.9 % |
| Promised 90 % margin on drag actually held | 86 % | 87 % |
| Full simulation, speed-up from starting at the prediction | 2.1× | 1.3× |

The check knows how wrong a prediction was almost perfectly. The usual way to check such models, the residual of the
flow equations, does not:

![Two scatter plots. Drift in the solver lines up with the true error, rank correlation 1.00. The equation residual is a cloud, rank correlation 0.51](docs/images/trust.svg)

Three honest caveats. The check is not free: it costs about a sixth of a full simulation. The margins held a little
less often than promised. And before the check, the AI's confidence in unfamiliar shapes is worth little, so the tool
shows no margin until the check is done. [All results](docs/research.md#results).

## What it can and can't tell you

This tunnel simulates **slow air around small things**: Reynolds numbers from 20 to 300, like a 2 cm model in a
light draught. It is a good place to see how shape and angle change a flow, and an honest test bed for AI that
checks itself.

It does **not** predict the drag of a real car or aircraft. Those flows are thousands of times more vigorous
and turbulent. Please don't use the numbers for engineering decisions. The [physics notes](docs/physics.md)
list the method, its validation and its known errors.

## Run it

You need [Node.js](https://nodejs.org) 24, [pnpm](https://pnpm.io) 10 and a browser with WebGPU. It is
tested in Chrome on an Apple M4; other current browsers with WebGPU should work but have not been tried.

```sh
pnpm install
pnpm dev
```

Open the address it prints. Pick a shape, or drop in an STL, OBJ or GLB file. Drag the model to turn it, drag
the air to look around.

## Train your own

The dataset, the network and every number in this file can be rebuilt from scratch. You also need
[uv](https://docs.astral.sh/uv/) for the Python part.

```sh
# 1. Simulate the cases (about 1.6 GB, a few hours on a laptop)
pnpm tunnel dataset --split calibration,test,unfamiliar,train --count 240,240,240,1350 --out data

# 2. Train and export the network (2.5 hours on two T4 GPUs)
cd training
uv run python -m windtunnel.train --out ../runs/main --steps 36000 --batch 8
uv run python -m windtunnel.export ../runs/main/state.pt ../apps/studio/public/model/surrogate.safetensors
cd ..

# 3. Solve the evaluation cases, calibrate the margins, print the report
pnpm tunnel evaluate --split calibration
pnpm tunnel calibrate
pnpm tunnel evaluate --split test
pnpm tunnel evaluate --split unfamiliar
pnpm tunnel report
```

## Find your way around

| | |
| --- | --- |
| [apps/studio](apps/studio) | The interactive tunnel |
| [apps/cli](apps/cli) | Data generation, evaluation, calibration, validation |
| [packages](packages) | Solver, network runtime, geometry, trust statistics and renderer, each usable on its own |
| [training](training) | The PyTorch model and its training |
| [docs/architecture.md](docs/architecture.md) | How the parts fit, and why |
| [docs/physics.md](docs/physics.md) | What is simulated, how well, and where it stops being true |
| [docs/research.md](docs/research.md) | Related work, the idea behind the check, and full results |

`pnpm check` runs the linter, the type checker and all tests. `cd training && uv run pytest` tests the Python
part.

## Licence

[Apache 2.0](LICENSE)
