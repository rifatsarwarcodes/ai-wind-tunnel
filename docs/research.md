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

<!-- results -->
