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

A sphere, 20 cells across, in the product's tunnel and in one with six times the cross-section, compared with
the Schiller–Naumann drag correlation for open air and with wake lengths from Johnson & Patel.

| Re | Drag, product tunnel (7.7 % blocked) | Drag, large tunnel (1.2 % blocked) | Reference drag | Wake, large tunnel | Reference wake |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 20 | 3.31 | 2.81 (+7.5 %) | 2.61 | none | |
| 50 | 1.87 | 1.63 (+5.8 %) | 1.54 | 0.40 D | 0.40 D |
| 100 | 1.29 | 1.13 (+3.3 %) | 1.09 | 0.87 D | 0.88 D |
| 200 | 0.93 | 0.81 (+0.3 %) | 0.81 | 1.43 D | 1.45 D |

The wake, which is the hard part of the flow, matches to within 2 %. Drag in the product tunnel is 16 to 27 %
above open air. Most of that excess disappears in the larger tunnel, so it comes from the walls, whose
influence is strongest in slow, sticky flow. What is left at low Reynolds numbers may be the remaining walls or
the grid; this test does not separate them.

Reference wake lengths are the values of Johnson & Patel as tabulated in a
[later comparison](https://pmc.ncbi.nlm.nih.gov/articles/PMC8896509/table/T6). Reproduce the table with
`pnpm tunnel validate --reynolds 20,50,100,200 --out evaluation/validation.json`; raw numbers are in
[evaluation/validation.json](../evaluation/validation.json).

## Known limits

- **Grid error.** Doubling the resolution at Re 300, the hardest condition, changes drag by 3.5 % for the
  aircraft, 2.9 % for the wing and 4.4 % for the sphere. That error is part of the training labels.
- **Walls.** The tunnel is real: its walls squeeze the flow and raise drag, by 16 to 27 % for a sphere that
  fills 7.7 % of it, less for slimmer bodies. Coefficients are tunnel values, not free-air values.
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
