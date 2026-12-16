import { mkdirSync, writeFileSync } from "node:fs";
import { dirname } from "node:path";
import { openGpu } from "@tunnel/gpu/node";
import { type Grid, latticeViscosity, Solver } from "@tunnel/solver";

/** Schiller & Naumann (1933): drag of a sphere in unbounded flow, for Reynolds numbers below 1000. */
export const schillerNaumann = (re: number): number => (24 / re) * (1 + 0.15 * re ** 0.687);

export interface SphereResult {
  reynolds: number;
  /** Share of the tunnel cross-section filled by the sphere. */
  blockage: number;
  drag: number;
  reference: number;
  /** Length of the recirculation bubble behind the sphere, in diameters. */
  bubble: number;
}

const DIAMETER = 20;
/** The product's tunnel, then a much larger one in which the walls hardly matter. */
const GRIDS: Grid[] = [
  { nx: 128, ny: 64, nz: 64 },
  { nx: 256, ny: 160, nz: 160 },
];

/** Compares sphere drag with the standard correlation in a small and a large tunnel. */
export async function validate(reynolds: readonly number[], out: string): Promise<void> {
  const gpu = await openGpu();
  const results: SphereResult[] = [];
  for (const grid of GRIDS) {
    const solver = await Solver.create(gpu, grid);
    const [cx, cy, cz] = [Math.min(80, grid.nx * 0.32), grid.ny / 2, grid.nz / 2];
    const sdf = new Float32Array(grid.nx * grid.ny * grid.nz);
    for (let i = 0; i < sdf.length; i++) {
      const x = i % grid.nx;
      const y = Math.floor(i / grid.nx) % grid.ny;
      const z = Math.floor(i / (grid.nx * grid.ny));
      sdf[i] = Math.hypot(x + 0.5 - cx, y + 0.5 - cy, z + 0.5 - cz) - DIAMETER / 2;
    }
    gpu.write(solver.sdf, sdf);
    solver.setGeometry();
    const area = (Math.PI * DIAMETER ** 2) / 4;
    for (const re of reynolds) {
      solver.setViscosity(latticeViscosity({ reynolds: re, length: DIAMETER }));
      solver.seedUniform();
      await solver.advance(Math.round((grid.nx / 0.08) * 1.6));
      solver.resetMean();
      const forces = await solver.advanceSampled(50, 20);
      const drag = forces.reduce((s, f) => s + f[0], 0) / forces.length / area;
      const mean = await gpu.readF32(solver.mean);
      const axis = (x: number): number => mean[(x + grid.nx * (cy + grid.ny * cz)) * 4];
      const tail = cx + DIAMETER / 2;
      let x = Math.ceil(tail);
      while (x < grid.nx - 1 && axis(x) < 0) x++;
      // Interpolate where the velocity on the axis changes sign.
      const exact = x - 0.5 + axis(x - 1) / Math.min(-1e-9, axis(x - 1) - axis(x));
      const result: SphereResult = {
        reynolds: re,
        blockage: area / (grid.ny * grid.nz),
        drag,
        reference: schillerNaumann(re),
        bubble: axis(Math.ceil(tail)) < 0 ? (exact - tail) / DIAMETER : 0,
      };
      results.push(result);
      const off = (100 * (drag / result.reference - 1)).toFixed(1);
      console.log(
        `Re ${re}  blockage ${(100 * result.blockage).toFixed(1)}%  Cd ${drag.toFixed(3)}` +
          `  reference ${result.reference.toFixed(3)} (${off}%)  bubble ${result.bubble.toFixed(2)} D`,
      );
    }
    solver.destroy();
  }
  mkdirSync(dirname(out), { recursive: true });
  writeFileSync(out, `${JSON.stringify(results, null, 2)}\n`);
  gpu.destroy();
}
