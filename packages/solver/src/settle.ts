import type { Gpu } from "@tunnel/gpu";
import type { FieldComparer } from "./compare.ts";
import type { ForceSample, Solver } from "./solver.ts";

const WINDOW = 500;
const SAMPLE_EVERY = 20;
const SAMPLES = WINDOW / SAMPLE_EVERY;
/** Consecutive windows must agree this closely, in velocity over inlet speed and in drag. */
const VELOCITY_TOLERANCE = 0.002;
const FORCE_TOLERANCE = 0.002;
/** Flows still changing after this many steps are treated as unsteady and averaged for longer. */
const PATIENCE = 6000;
const AVERAGING = 6000;

export interface SettleProgress {
  steps: number;
  /** Window-averaged force; divide by frontal area for coefficients. */
  force: ForceSample;
  /** Change in the mean velocity field since the previous window. */
  change: number;
  state: "developing" | "averaging" | "steady" | "unsteady";
}

const average = (samples: readonly ForceSample[]): ForceSample => {
  const at = (a: 0 | 1 | 2): number => samples.reduce((s, f) => s + f[a], 0) / samples.length;
  return [at(0), at(1), at(2)];
};

/**
 * Runs a seeded solver until its mean flow stops changing, reporting after every window. When the
 * last report arrives, `solver.mean` holds the result.
 *
 * Training labels, verifications and cold-start baselines all stop by this one rule, so their step
 * counts can be compared directly.
 */
export async function* settle(
  gpu: Gpu,
  solver: Solver,
  comparer: FieldComparer,
): AsyncGenerator<SettleProgress, SettleProgress> {
  const previous = gpu.storage("settle.previous", solver.mean.size);
  try {
    let last: ForceSample | undefined;
    while (solver.steps < PATIENCE) {
      solver.resetMean();
      const force = await runWindow(solver);
      let change = Number.POSITIVE_INFINITY;
      if (last) {
        change = (await comparer.distance(solver.mean, previous, solver.sdf)).velocity;
        const size = Math.hypot(...force);
        const moved = Math.hypot(...force.map((v, a) => v - (last as ForceSample)[a]));
        if (change < VELOCITY_TOLERANCE && moved < FORCE_TOLERANCE * size) {
          const done: SettleProgress = { steps: solver.steps, force, change, state: "steady" };
          yield done;
          return done;
        }
      }
      if (!Number.isFinite(force[0])) throw new Error("The simulation became unstable");
      yield { steps: solver.steps, force, change, state: "developing" };
      last = force;
      gpu.submit((e) => e.copyBufferToBuffer(solver.mean, 0, previous, 0, previous.size));
    }
    solver.resetMean();
    const windows: ForceSample[] = [];
    let report: SettleProgress;
    do {
      windows.push(await runWindow(solver));
      const done = windows.length * WINDOW >= AVERAGING;
      report = {
        steps: solver.steps,
        force: average(windows),
        change: Number.NaN,
        state: done ? "unsteady" : "averaging",
      };
      yield report;
    } while (report.state === "averaging");
    return report;
  } finally {
    previous.destroy();
  }
}

/** Advances one window, adding its samples to the running mean. */
export async function runWindow(solver: Solver): Promise<ForceSample> {
  const forces = solver.advanceSampled(SAMPLES, SAMPLE_EVERY);
  return average(await forces);
}
