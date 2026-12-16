# Physics

## What is simulated

Incompressible-limit air flow around a fixed body in a square tunnel with frictionless walls, at Reynolds
numbers from 20 to 300 based on the body's overall length.

**This is slow, small-scale flow.** A Reynolds number of 150 is a 2 cm model in an 11 cm/s draught. A real
car on a motorway is at several million, where the flow is turbulent and drag coefficients are very different.
The tool is right about the flow it simulates and says nothing about full-scale cars. The range was chosen
because it can be resolved honestly on the grid, without a turbulence model whose errors would be hidden
inside the "truth".

## Method

| | |
| --- | --- |
| Lattice | D3Q19, regularized collision (Latt & Chopard), 32-bit floats stored as deviations from rest |
| Grid | 128 × 64 × 64 cells, body length up to 48 cells |
| Body surface | Linearly interpolated bounce-back (Bouzidi et al.), wall positions from the distance field |
| Forces | Momentum exchange over every link that crosses the surface |
| Open ends | Characteristic: sound leaves, inlet speed and outlet pressure are steered slowly |
| Side walls | Frictionless (mirror) |
| Inlet speed | 0.08 lattice units, Mach 0.14 |
| Starting state | Velocity and pressure plus the viscous stress rebuilt from velocity gradients |

A run counts as settled when the mean velocity field and the force each change by less than 0.2 % between
two windows of 500 steps. Flows that are still changing after 6000 steps are averaged over another 6000 and
marked unsteady.

## Validation

<!-- validation -->

## Known limits

- **Grid error.** Doubling the resolution at Re 300, the hardest condition, changes drag by 3.5 % for the
  aircraft, 2.9 % for the wing and 4.4 % for the sphere. That error is part of the training labels.
- **Walls.** The tunnel is real: its walls squeeze the flow and raise drag, by about 15 % for the bluntest
  bodies. Coefficients are tunnel values, not free-air values.
- **Sharp edges** are trimmed by a fraction of a cell. A cube seen edge-on loses about 6 % of its frontal
  area. Solver and measurement see the same trimmed shape.
- **Thin parts** below one cell (about 2 % of the body length) disappear.
- **No ground, no moving parts.** Cars float in mid-air and rotors stand still.

## References

- J. Latt, B. Chopard, *Lattice Boltzmann method with regularized pre-collision distribution functions*,
  Math. Comput. Simul. 72 (2006).
- M. Bouzidi, M. Firdaouss, P. Lallemand, *Momentum transfer of a Boltzmann-lattice fluid with boundaries*,
  Phys. Fluids 13 (2001).
- L. Schiller, A. Naumann, *Über die grundlegenden Berechnungen bei der Schwerkraftaufbereitung*,
  Z. VDI 77 (1933).
- T. A. Johnson, V. C. Patel, *Flow past a sphere up to a Reynolds number of 300*, J. Fluid Mech. 378
  (1999), [doi:10.1017/S0022112098003206](https://doi.org/10.1017/S0022112098003206).
