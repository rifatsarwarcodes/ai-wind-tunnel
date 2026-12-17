# Architecture

## The idea in one picture

```mermaid
flowchart LR
  shape[Shape] --> field[Distance field]
  field --> net[Neural network]
  net -->|prediction| solver[Solver]
  net -->|own doubt, before the check| trust[Trust]
  solver -->|drift and pace over 500 steps| trust
  solver -->|keeps running| truth[Verified flow]
  solver -.->|training cases| net
  trust -.->|calibrated on solved cases| trust
```

There is **one solver**. It writes the training data, it audits predictions, and it verifies them on
request. It is the same WGSL source each time, running on Dawn in Node and on the visitor's GPU in the
browser. That single decision shapes the rest:

- A difference between the AI and the simulation is always an AI error. It can never be a difference in
  set-up, boundary conditions, units or mesh.
- The true answer is a fixed point of the auditor. If the prediction is right, running the solver on it
  changes nothing. See [research.md](research.md) for why this matters.
- No server is needed. Shapes never leave the visitor's computer, and hosting is a static folder.

## Packages

| Package | Job | Depends on |
| --- | --- | --- |
| `gpu` | Opens a device in Node or the browser, compiles kernels, moves buffers | |
| `geometry` | Files and parametric shapes → distance field, placement in the tunnel | `gpu` |
| `solver` | The lattice Boltzmann wind tunnel and the rule for "settled" | `gpu` |
| `surrogate` | Runs the trained network in WebGPU | `gpu` |
| `trust` | Statistics: calibration, error bounds, verdicts. No GPU, no I/O | |
| `engine` | Predict → audit → verify for one case | all above |
| `view` | Draws the tunnel from GPU buffers | `gpu` |
| `apps/cli` | Data generation, evaluation, calibration, validation | `engine` |
| `apps/studio` | The interactive tunnel | `engine`, `view` |
| `training` | PyTorch model, training and export (Python) | |

Dependencies point one way. `solver` does not know a network exists, `surrogate` does not know about
physics, and `trust` could judge any other simulator.

## Data flow on the GPU

All fields share one layout: `vec4(u, v, w, cp)` per cell, x fastest, velocity relative to the inlet. The
network's output buffer is therefore directly the solver's starting state and the renderer's input.
During a drag nothing large is copied to the CPU; only the 128-voxel bottleneck is read back, to compute
the force coefficients.

The renderer keeps its own eased copy of the flow. When an audit corrects a prediction, the threads visibly
move to their new place instead of jumping.

## Decisions

**WebGPU and TypeScript instead of CUDA and Python for the solver.** It reaches about 550 million cell
updates per second on a base M4, enough to solve a full case in a few seconds. Writing it once for both
data generation and the browser removed a whole class of mismatch bugs.

**Our own network runtime instead of ONNX Runtime Web.** The network needs six kernel types. Writing them
keeps activations on the solver's device without copies, and the bundle stays near 100 kB of compressed
script. A test compares every output with PyTorch, for all eight symmetries, in 16-bit and 32-bit mode.

**A convolutional network instead of a transformer or neural operator.** With 1,326 training cases and a
regular grid, locality is a useful assumption. The design is also measured, not only argued: depthwise 3D
convolutions looked attractive on paper and were forty times slower to train on this hardware.

**Reynolds number enters through layer biases only.** They are computed on the CPU, so changing the speed
adds no GPU work and needs no extra kernels.

**Regularized collisions.** The first version used two relaxation times. It matched the sphere reference but
blew up for blunt bodies above Re 180. The regularized model is stable over the whole range and closer to
the fine-grid answer for thin shapes.

**Characteristic open boundaries.** With a fixed inlet and outlet, sound waves bounced along the tunnel and drag
rang by 30 %. Letting waves leave through both ends made the labels clean after about 3000 steps.

**Drag is read from averages and peaks of normalised features.** The network predicts drag from its coarsest
level. An average over the whole tunnel alone blurs the body, so the strongest response of each feature is
added. Unnormalised, those peaks had no upper bound: one training run diverged after 14,000 steps. Scaling every
voxel to unit size first fixed that and more than halved the drag error at the same step.

**Training survives divergence.** A non-finite loss rolls back to the checkpoint before the last one and continues
at half the learning rate. After a few failures it stops with an error instead of burning hours.

**Whole cases as the unit of calibration.** See [research.md](research.md).

## Failure handling

- The solver checks for non-finite forces and stops with a clear message.
- Any change in the studio raises a revision number. Work that belongs to an older revision stops at its
  next step, so results can never be shown for the wrong pose.
- The solver submits 40 steps at a time, so the page keeps drawing while it runs.
- Device loss, missing WebGPU, unreadable files and meshes without an inside each have their own message.
