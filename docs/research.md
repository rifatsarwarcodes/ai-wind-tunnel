# Research notes

What others have done, what this project borrows, and what it tries that we did not find elsewhere.
Searches were made in December 2026.

## Where the field is

**Real-time neural wind tunnels exist, for people with data centres.** NVIDIA's
[real-time wind tunnel blueprint](https://build.nvidia.com/nvidia/digital-twins-for-fluid-simulation) predicts
flow around cars from an STL file. It asks for at least two RTX GPUs with 40 GB each. Research models such as
[AB-UPT](https://arxiv.org/html/2510.15808v1) reach impressive accuracy on cars and aircraft, trained on
large turbulent data sets. None of the product material we found shows a user how sure the model is.

**Unfamiliar shapes are the known weak spot.** [CarBench](https://web.mit.edu/decode/www/carbench/) and
[Emmi AI's transonic benchmark](https://arxiv.org/abs/2511.21474) both single out generalisation to new
geometry. That is precisely what happens when anyone can upload a file.

**Self-checking is an active topic.** The closest work is
[NeuroForge](https://arxiv.org/abs/2607.10333) (2026): a 2D airfoil surrogate that checks itself with the
residual of the governing equations, evaluated by finite differences. It ranks cases usefully, and it
explains carefully why the method has a ceiling: the finite-difference residual is **not zero at the true
solution**, so a low residual does not imply a low error. Its fallback to a real solver is left as a stub.
[ANCHOR](https://arxiv.org/abs/2512.19643) uses a residual estimate to hand time-dependent problems over to a
classical solver. [Calibrated physics-informed UQ](https://arxiv.org/abs/2502.04406) gives conformal
guarantees without labels, but for the residual, not for the error in the flow.

**Warm starts work.** Starting a solver from a neural prediction saves iterations for
[transonic aircraft](https://arxiv.org/abs/2611.01240) (2 to 4 times) and for
[lattice Boltzmann flow in porous media](https://arxiv.org/abs/2604.27158) (up to 70 %).

## What is different here

### The solver is the auditor

A steady flow is a fixed point of the solver that produced it. So the direct way to ask "is this prediction
right?" is to load it into that solver, run a few hundred steps, and measure how far it drifts.

- At the true answer the drift is zero up to the solver's own convergence tolerance. The floor that limits
  finite-difference residuals does not exist, because the checking operator *is* the operator that
  defined the truth, boundaries included. A [test](../packages/solver/test/solver.test.ts) pins this down.
- The drift comes with an improved answer. After the audit we show the audited flow, not the raw prediction.
- The audit is the beginning of the verification. If the user wants certainty, the same run continues.

We found residual checks, warm starts and scheduled hand-overs in the literature, but no earlier use of a
production solver's own drift as a calibrated trust score for a steady surrogate. This is a statement about
what our searches turned up, not a claim of priority.

### Symmetry as a second opinion

A square tunnel with frictionless walls has eight exact symmetries. Mirroring or turning the body must mirror
or turn the flow. They are used three times: to multiply the training data by eight, to average eight
predictions into a better one, and to measure how much those eight disagree. The physics cannot cause
disagreement, so all of it is model error, obtained from one network without training an ensemble.

### Honest margins

Margins come from split conformal prediction. Four choices make them mean what they say:

1. **The unit is a case, not a cell.** Half a million cells of one flow are strongly correlated. Treating them
   as independent samples produces narrow margins that fail. Every calibration case here is a different
   shape, attitude and speed, drawn the same way as the test cases.
2. **The margin is on the error itself**: relative velocity error near the body, and drag. Not on a residual.
3. **One signal per stage.** Before the check it is the network's own doubt. After it, it is the *pace*: how far the
   solver still moved the flow in the last quarter of the audit. The total *drift* says how wrong the
   prediction was, the pace says how wrong the checked flow may still be. A first version combined all
   signals in a regression. It fitted slightly better, gave one of them a negative weight, and could not be trusted
   on strange shapes.
4. **The cases look like what people do.** The first version trained and calibrated on randomly tumbled shapes only.
   Its margins held on the statistics and failed on the very first screen: a car standing straight, a pose that random
   rotations never produce, had 9 % more drag than predicted with a promised margin of 4 %. Now every third case is
   straight or turned about a single axis, in all splits.

The promise only covers shapes like those in calibration. For anything that looks worse than everything seen
in calibration, the interface withdraws the margin instead of printing a comfortable number.

### The picture shows the doubt

Each line of air is drawn as a bundle of strands. Doubt gathered along the way pushes the strands apart, so a
thread frays where the model is unsure and pulls tight again when the solver has settled the question.

## Results

All numbers are from 480 cases that played no part in training or calibration: 240 with the kinds of shape the
network was trained on, and 240 with kinds it never saw (drones, aircraft, rings, cups). Errors are measured against
the full simulation, near the body, relative to the wind speed. Raw results are in [evaluation](../evaluation); print
these tables with `pnpm tunnel report`.

**What we take from them**

- The drift of the solver ranks predictions by their true error almost perfectly, also for unfamiliar shapes, where the
  network's own confidence is clearly weaker. The finite-difference residual hardly ranks them at all.
- Prediction and check need each other. Five hundred steps from still air leave a typical drag error of 3.9 %. The same 500
  steps from the prediction leave less than 0.1 %.
- The network alone is not good enough for new kinds of shape: 8.6 % typical drag error, 14.5 % for drones. The
  check brings that to 0.3 %.

**Where it falls short**

- Margins on familiar shapes held in 84 to 91 % of cases instead of 90 %. With 120 calibration and 240 test cases, chance alone
  explains a few points, but most results lie on the low side.
- Before the check, margins are worthless on unfamiliar shapes (18 to 24 %). The studio therefore shows a margin
  only after the check.
- The checked doubt map is a guide, not a guarantee, on unfamiliar shapes: it bounds 90 % of the cells in 57 % of cases.
- In wakes that never settle (17 of the 480 cases) the drift can understate the error, by up to a factor of 2.4.
- The check costs 500 steps, about a sixth of a full simulation. A residual is almost free. The comparison is
  between a cheap signal that does not work here and an affordable one that does.
- The finite-difference residual was computed on the same grid with central differences and no further tuning. A
  more careful version may do better.
- "Full simulation" is the same solver. It has errors of its own, described in [physics.md](physics.md).

### Accuracy

**familiar shapes** (240 cases)

|  | Flow error, median | 90th percentile | Drag error, median | 90th percentile |
| --- | --- | --- | --- | --- |
| AI prediction | 0.9 % | 2.2 % | 0.6 % | 2.0 % |
| after a 250-step check | 0.2 % | 1.3 % | 0.1 % | 0.5 % |
| after a 500-step check | 0.1 % | 0.8 % | 0.0 % | 0.2 % |
| after a 1000-step check | 0.0 % | 0.4 % | 0.0 % | 0.1 % |
| no AI: 250 steps from rest | 10.2 % | 18.4 % | 12.3 % | 18.2 % |
| no AI: 500 steps from rest | 4.3 % | 11.0 % | 3.9 % | 10.3 % |
| no AI: 1000 steps from rest | 0.8 % | 5.4 % | 0.6 % | 3.7 % |

**unfamiliar shapes** (240 cases)

|  | Flow error, median | 90th percentile | Drag error, median | 90th percentile |
| --- | --- | --- | --- | --- |
| AI prediction | 3.4 % | 9.2 % | 8.6 % | 17.8 % |
| after a 250-step check | 1.4 % | 5.8 % | 1.1 % | 2.9 % |
| after a 500-step check | 0.6 % | 3.4 % | 0.3 % | 1.9 % |
| after a 1000-step check | 0.1 % | 1.2 % | 0.1 % | 0.8 % |

### Does it know when it is wrong?

Rank correlation between each signal and a true error. 1 means the signal sorts the cases perfectly from best to worst.

| Signal for the error of the **prediction** | familiar shapes | unfamiliar shapes | both together |
| --- | --- | --- | --- |
| Equation residual, finite differences (usual approach) | 0.20 | 0.17 | 0.51 |
| Disagreement between symmetric views | 0.95 | 0.86 | 0.94 |
| Error the network expects | 0.97 | 0.78 | 0.92 |
| **Solver drift, 250 steps** | 0.99 | 0.97 | 0.99 |
| **Solver drift, 500 steps** | 1.00 | 0.99 | 1.00 |

| Signal for the error that **remains after the check** | familiar shapes | unfamiliar shapes | both together |
| --- | --- | --- | --- |
| Error the network expects | 0.90 | 0.79 | 0.90 |
| Solver drift, 500 steps | 0.93 | 0.77 | 0.87 |
| **Pace of the solver at the end of the check** | 0.97 | 0.97 | 0.97 |

The drift is also the right size, not just the right order: the true error is 1.03 times the drift, and between 1.00 and 1.23 times in nine cases out of ten.

The finite-difference residual of the *true* solution is 71 % of the prediction's residual (median). That floor is why a small residual does not mean a small error.

### Do the promised margins hold?

Target: 90 %.

| Promise | familiar shapes | unfamiliar shapes |
| --- | --- | --- |
| Flow error bound, predicted | 84 % | 18 % |
| Drag interval, predicted | 91 % (typically ± 1.8 %) | 24 % (typically ± 4.1 %) |
| Doubt map bounds 90 % of cells, predicted | 88 % | 3 % |
| Flagged as unfamiliar, predicted | 1 % | 16 % |
| Flow error bound, audited | 86 % | 98 % |
| Drag interval, audited | 86 % (typically ± 0.1 %) | 87 % (typically ± 0.7 %) |
| Doubt map bounds 90 % of cells, audited | 85 % | 57 % |
| Flagged as unfamiliar, audited | 0 % | 30 % |

### Does starting from the prediction save time?

|  | Steps from rest | Steps from the prediction | Speed-up (geometric mean) | Slower than from rest |
| --- | --- | --- | --- | --- |
| familiar shapes (231 steady cases) | 3000 | 1500 | 2.11× | 0 % |
| unfamiliar shapes (230 steady cases) | 3000 | 2000 | 1.31× | 0 % |
