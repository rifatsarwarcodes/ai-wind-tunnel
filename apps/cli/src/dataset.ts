import { existsSync, mkdirSync } from "node:fs";
import { join } from "node:path";
import { BodyPlacer, bodyFromSdf, placementOf } from "@tunnel/geometry";
import { openGpu } from "@tunnel/gpu/node";
import {
  FieldComparer,
  latticeViscosity,
  type SettleProgress,
  Solver,
  settle,
  TUNNEL,
} from "@tunnel/solver";
import { makeCase, type Split } from "./cases.ts";
import { writeFlow } from "./flow-file.ts";

/** Solves the first `count` cases of each split. Finished files are skipped, so runs can resume. */
export async function generate(
  dir: string,
  splits: readonly { split: Split; count: number }[],
): Promise<void> {
  const gpu = await openGpu();
  const solver = await Solver.create(gpu, TUNNEL);
  const placer = await BodyPlacer.create(gpu, TUNNEL, TUNNEL.center);
  const comparer = await FieldComparer.create(gpu, TUNNEL);
  const jobs = splits.flatMap(({ split, count }) => {
    mkdirSync(join(dir, split), { recursive: true });
    return Array.from({ length: count }, (_, index) => ({ split, index }));
  });

  for (const { split, index } of jobs) {
    const { id, family, shape, rotation, reynolds } = makeCase(split, index);
    const path = join(dir, split, `${id}.flow`);
    if (existsSync(path)) continue;
    const start = performance.now();
    const body = await bodyFromSdf(gpu, shape);
    const placement = placementOf(body);
    placer.setBody(body);
    placer.write(solver.sdf, placement, rotation);
    const area = await placer.frontalArea();
    solver.setGeometry();
    solver.setViscosity(latticeViscosity({ reynolds, length: placement.length }));
    solver.seedUniform();
    let last: SettleProgress | undefined;
    for await (const progress of settle(gpu, solver, comparer)) last = progress;
    if (!last) throw new Error("The solver reported nothing");
    const [drag, side, lift] = last.force.map((f) => f / area);
    const seconds = (performance.now() - start) / 1000;
    writeFlow(path, {
      header: {
        id,
        split,
        family,
        dims: [TUNNEL.nx, TUNNEL.ny, TUNNEL.nz],
        reynolds,
        length: placement.length,
        area,
        coefficients: [drag, side, lift],
        steady: last.state === "steady",
        steps: last.steps,
        seconds,
      },
      sdf: await gpu.readF32(solver.sdf),
      field: await gpu.readF32(solver.mean),
    });
    console.log(
      `${id} ${family.padEnd(9)} Re ${reynolds.toFixed(0).padStart(3)}  Cd ${drag.toFixed(3)}` +
        `  ${last.state} after ${last.steps} steps, ${seconds.toFixed(1)} s`,
    );
  }
  gpu.destroy();
}
