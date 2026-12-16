import { REGION } from "@tunnel/engine";
import { TUNNEL } from "@tunnel/solver";

/**
 * Root-mean-square finite-difference residual of the steady incompressible Navier-Stokes equations
 * near the body. This is the usual way to self-check a surrogate, kept as the baseline the solver
 * audit has to beat. Units: cells and inlet speed.
 *
 * @param viscosity Kinematic viscosity over (inlet speed × cell), i.e. 1 / cell Reynolds number.
 */
export function differenceResidual(
  flow: Float32Array,
  sdf: Float32Array,
  viscosity: number,
): number {
  const { nx, ny, nz } = TUNNEL;
  const offsets = [1, nx, nx * ny];
  let sum = 0;
  let count = 0;
  for (let z = 1; z < nz - 1; z++) {
    for (let y = 1; y < ny - 1; y++) {
      for (let x = 1; x < nx - 1; x++) {
        const i = x + nx * (y + ny * z);
        if (sdf[i] <= 0 || sdf[i] >= REGION) continue;
        if (offsets.some((o) => sdf[i + o] <= 0 || sdf[i - o] <= 0)) continue;
        const slope = (c: number, a: number): number =>
          (flow[(i + offsets[a]) * 4 + c] - flow[(i - offsets[a]) * 4 + c]) / 2;
        sum += (slope(0, 0) + slope(1, 1) + slope(2, 2)) ** 2;
        for (let c = 0; c < 3; c++) {
          let momentum = slope(3, c) / 2;
          for (let a = 0; a < 3; a++) {
            const [lo, hi] = [flow[(i - offsets[a]) * 4 + c], flow[(i + offsets[a]) * 4 + c]];
            momentum += (flow[i * 4 + a] * (hi - lo)) / 2;
            momentum -= viscosity * (hi + lo - 2 * flow[i * 4 + c]);
          }
          sum += momentum ** 2;
        }
        count += 1;
      }
    }
  }
  return Math.sqrt(sum / count);
}
