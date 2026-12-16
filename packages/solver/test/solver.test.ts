import type { Gpu } from "@tunnel/gpu";
import { openGpu } from "@tunnel/gpu/node";
import { beforeAll, describe, expect, it } from "vitest";
import { FieldComparer, type Grid, latticeViscosity, Solver } from "../src/index.ts";
import { DIRECTIONS, OPPOSITE, WEIGHTS } from "../src/lattice.ts";

const GRID: Grid = { nx: 64, ny: 32, nz: 32 };
const CELLS = GRID.nx * GRID.ny * GRID.nz;

function field(f: (x: number, y: number, z: number) => number): Float32Array {
  const out = new Float32Array(CELLS);
  for (let i = 0; i < CELLS; i++) {
    const x = i % GRID.nx;
    const y = Math.floor(i / GRID.nx) % GRID.ny;
    out[i] = f(x + 0.5, y + 0.5, Math.floor(i / (GRID.nx * GRID.ny)) + 0.5);
  }
  return out;
}

describe("the D3Q19 lattice", () => {
  it("has the moments that make it recover the Navier-Stokes equations", () => {
    const sum = (f: (c: readonly number[]) => number): number =>
      DIRECTIONS.reduce((s, c, i) => s + WEIGHTS[i] * f(c), 0);
    expect(sum(() => 1)).toBeCloseTo(1, 12);
    expect(sum((c) => c[0] * c[0])).toBeCloseTo(1 / 3, 12);
    expect(sum((c) => c[0] * c[1])).toBeCloseTo(0, 12);
    expect(sum((c) => c[0] ** 2 * c[1] ** 2)).toBeCloseTo(1 / 9, 12);
    expect(sum((c) => c[0] ** 4)).toBeCloseTo(1 / 3, 12);
  });

  it("stores directions next to their opposites", () => {
    for (let i = 1; i < 19; i += 2) expect(OPPOSITE[i]).toBe(i + 1);
  });
});

describe("the solver", () => {
  let gpu: Gpu;
  let solver: Solver;

  const place = (sdf: Float32Array, reynolds: number, length: number): void => {
    gpu.write(solver.sdf, sdf);
    solver.setGeometry();
    solver.setViscosity(latticeViscosity({ reynolds, length }));
  };

  beforeAll(async () => {
    gpu = await openGpu();
    solver = await Solver.create(gpu, GRID);
  });

  it("leaves undisturbed air undisturbed", async () => {
    place(
      field(() => 50),
      50,
      10,
    );
    solver.seedUniform();
    await solver.advance(400);
    const [force] = await solver.advanceSampled(1, 1);
    const mean = await gpu.readF32(solver.mean);
    let worst = 0;
    for (let i = 0; i < CELLS; i++) {
      worst = Math.max(worst, Math.abs(mean[i * 4] - 1), Math.abs(mean[i * 4 + 1]));
    }
    expect(worst).toBeLessThan(1e-4);
    expect(force).toEqual([0, 0, 0]);
  });

  it("keeps a centred sphere free of side forces and slows the air behind it", async () => {
    place(
      field((x, y, z) => Math.hypot(x - 20, y - 16, z - 16) - 5),
      40,
      10,
    );
    solver.seedUniform();
    await solver.advance(1500);
    solver.resetMean();
    const forces = await solver.advanceSampled(20, 10);
    const average = [0, 1, 2].map((a) => forces.reduce((s, f) => s + f[a], 0) / 20);
    const drag = average[0] / (Math.PI * 25);
    // The unbounded value is 1.8; a blockage of 8 % raises it.
    expect(drag).toBeGreaterThan(1.8);
    expect(drag).toBeLessThan(2.6);
    expect(Math.abs(average[1])).toBeLessThan(1e-3 * average[0]);
    expect(Math.abs(average[2])).toBeLessThan(1e-3 * average[0]);
    const mean = await gpu.readF32(solver.mean);
    const at = (x: number): number => mean[(x + GRID.nx * (16 + GRID.ny * 16)) * 4];
    expect(at(27)).toBeLessThan(0.3);
    expect(at(5)).toBeGreaterThan(0.8);
  });

  it("treats a settled flow as a fixed point, which is what makes an audit meaningful", async () => {
    place(
      field((x, y, z) => Math.hypot(x - 20, y - 16, z - 16) - 5),
      40,
      10,
    );
    solver.seedUniform();
    await solver.advance(4000);
    solver.resetMean();
    await solver.advanceSampled(40, 10);
    const settled = gpu.storage("settled", solver.mean.size);
    gpu.submit((e) => e.copyBufferToBuffer(solver.mean, 0, settled, 0, settled.size));
    const comparer = await FieldComparer.create(gpu, GRID);
    solver.seed(settled);
    await solver.advance(250);
    solver.resetMean();
    await solver.advanceSampled(25, 10);
    const drift = await comparer.distance(solver.mean, settled, solver.sdf);
    expect(drift.velocity).toBeLessThan(2e-3);
  });

  it("forgets an earlier run completely, even one that blew up", async () => {
    place(
      field((x, y, z) => Math.hypot(x - 20, y - 16, z - 16) - 5),
      40,
      10,
    );
    gpu.write(solver.mean, new Float32Array(CELLS * 4).fill(Number.NaN));
    solver.seedUniform();
    await solver.advanceSampled(2, 10);
    expect((await gpu.readF32(solver.mean)).every(Number.isFinite)).toBe(true);
  });
});
