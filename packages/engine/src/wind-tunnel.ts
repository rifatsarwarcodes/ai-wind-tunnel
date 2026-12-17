import { type Body, BodyPlacer, type Mat3, type Placement, placementOf } from "@tunnel/geometry";
import type { Gpu } from "@tunnel/gpu";
import {
  FieldComparer,
  latticeViscosity,
  type SettleProgress,
  Solver,
  settle,
  TUNNEL,
} from "@tunnel/solver";
import { Surrogate } from "@tunnel/surrogate";
import { type Calibration, type CaseEvidence, type Judgement, judge } from "@tunnel/trust";
import { DoubtMap, type FieldEvidence } from "./doubt.ts";

/** Solver steps in an audit: about a fifth of a full simulation from rest. */
export const AUDIT_STEPS = 500;
/** Symmetric views in a careful prediction. Margins are calibrated for exactly this many. */
export const CAREFUL_VIEWS = 8;

export interface Pose {
  rotation: Mat3;
  /** Based on the body's overall length. */
  reynolds: number;
}

type Coefficients = [drag: number, side: number, lift: number];

export interface Estimate {
  coefficients: Coefficients;
  evidence: CaseEvidence;
  /** Missing after a quick prediction, or when the tunnel was opened without a calibration. */
  judgement?: Judgement;
  /** Frontal area in cells². */
  area: number;
  milliseconds: number;
}

export interface VerifyProgress {
  state: SettleProgress["state"];
  /** Total solver steps, the audit included. */
  steps: number;
  coefficients: Coefficients;
  change: number;
}

/**
 * Predict, audit, verify: one case at increasing levels of certainty.
 *
 * 1. `predict` asks the network. Milliseconds, with the network's own doubt.
 * 2. `audit` loads the prediction into the real solver and lets it run briefly. The true flow is a
 *    fixed point of that solver, so a good prediction stays put and a bad one drifts. Because the
 *    auditor is the very operator that defined the training labels, there is no residual left at
 *    the true answer to hide behind.
 * 3. `verify` simply keeps that run going until it settles. Nothing from the audit is thrown away.
 */
export class WindTunnel {
  readonly gpu: Gpu;
  /** The flow at the current stage; contents change in place. */
  readonly flow: GPUBuffer;
  /** Distance field belonging to `flow`, in cells. */
  readonly sdf: GPUBuffer;
  readonly doubt: GPUBuffer;

  private readonly solver: Solver;
  private readonly surrogate: Surrogate;
  private readonly placer: BodyPlacer;
  private readonly comparer: FieldComparer;
  private readonly map: DoubtMap;
  /** Mean flow over the second-to-last quarter of the audit. */
  private readonly earlier: GPUBuffer;
  private readonly calibration?: Calibration;
  private placement: Placement = { scale: 1, length: 1 };
  private pose?: Pose;
  private area = 1;
  private seeded = false;
  private dragDoubt = 0;

  static async create(
    gpu: Gpu,
    model: ArrayBuffer,
    calibration?: Calibration,
  ): Promise<WindTunnel> {
    const solver = await Solver.create(gpu, TUNNEL);
    const [surrogate, placer, comparer] = await Promise.all([
      Surrogate.create(gpu, model, TUNNEL, solver.sdf),
      BodyPlacer.create(gpu, TUNNEL, TUNNEL.center),
      FieldComparer.create(gpu, TUNNEL),
    ]);
    const earlier = gpu.storage("tunnel.earlier", solver.mean.size);
    const map = await DoubtMap.create(gpu, TUNNEL, {
      sdf: solver.sdf,
      claims: surrogate.doubt,
      predicted: surrogate.flow,
      earlier,
      solved: solver.mean,
    });
    return new WindTunnel(gpu, solver, surrogate, placer, comparer, map, earlier, calibration);
  }

  private constructor(
    gpu: Gpu,
    solver: Solver,
    surrogate: Surrogate,
    placer: BodyPlacer,
    comparer: FieldComparer,
    map: DoubtMap,
    earlier: GPUBuffer,
    calibration?: Calibration,
  ) {
    this.gpu = gpu;
    this.solver = solver;
    this.surrogate = surrogate;
    this.placer = placer;
    this.comparer = comparer;
    this.map = map;
    this.earlier = earlier;
    this.calibration = calibration;
    this.doubt = map.field;
    this.flow = gpu.storage("tunnel.flow", solver.mean.size);
    this.sdf = gpu.storage("tunnel.sdf", solver.sdf.size);
  }

  setBody(body: Body): void {
    this.placement = placementOf(body);
    this.placer.setBody(body);
    this.pose = undefined;
  }

  /** Cells per body unit, for drawing the body at the right size. */
  get scale(): number {
    return this.placement.scale;
  }

  async setPose(pose: Pose): Promise<void> {
    this.placer.write(this.solver.sdf, this.placement, pose.rotation);
    this.seeded = false;
    this.pose = pose;
    this.area = await this.placer.frontalArea();
  }

  /** Places a case directly from a tunnel-frame distance field, bypassing the body. */
  setField(sdf: Float32Array, length: number, reynolds: number, area: number): void {
    this.gpu.write(this.solver.sdf, sdf);
    this.placement = { scale: 1, length };
    this.pose = { rotation: [1, 0, 0, 0, 1, 0, 0, 0, 1], reynolds };
    this.area = area;
    this.seeded = false;
  }

  /**
   * `quick` takes one look, for use while something is being dragged. It cannot contradict itself,
   * so it comes without a judgement: reading its silence as confidence would be wrong.
   */
  async predict(mode: "quick" | "careful"): Promise<Estimate> {
    const start = performance.now();
    const views = mode === "careful" ? CAREFUL_VIEWS : 1;
    const { reynolds } = this.requirePose();
    const { coefficients, expected, disagreement } = await this.surrogate.predict(
      reynolds / this.placement.length,
      this.area,
      views,
    );
    this.dragDoubt = Math.hypot(expected[0], disagreement[0]);
    this.seeded = false;
    this.show(this.surrogate.flow);
    const estimate = this.report(coefficients, await this.map.measure(false), start);
    return mode === "careful" ? estimate : { ...estimate, judgement: undefined };
  }

  /**
   * Predicted coefficients for several poses, one network pass each. What is on display stays
   * untouched, but the tunnel is left in the last pose: set the pose again before auditing.
   */
  async *sweep(poses: readonly Pose[]): AsyncGenerator<Coefficients> {
    for (const pose of poses) {
      await this.setPose(pose);
      const cellReynolds = pose.reynolds / this.placement.length;
      yield (await this.surrogate.predict(cellReynolds, this.area, 1)).coefficients;
    }
  }

  /** Runs the solver on the latest prediction for `steps` and measures how far it moves. */
  async audit(steps = AUDIT_STEPS): Promise<Estimate> {
    const start = performance.now();
    this.seedFromPrediction();
    // The first half lets the solver react. Comparing the two quarters after it shows the pace.
    const every = 5;
    const samples = Math.floor(steps / 4 / every);
    await this.solver.advance(steps - 2 * samples * every);
    this.solver.resetMean();
    await this.solver.advanceSampled(samples, every);
    this.gpu.submit((e) => {
      e.copyBufferToBuffer(this.solver.mean, 0, this.earlier, 0, this.earlier.size);
    });
    this.solver.resetMean();
    const forces = await this.solver.advanceSampled(samples, every);
    this.show(this.solver.mean);
    const mean = (a: number): number => forces.reduce((s, f) => s + f[a], 0) / samples / this.area;
    return this.report([mean(0), mean(1), mean(2)], await this.map.measure(true), start);
  }

  /** Continues the audited run, or starts one, until the flow settles. Stops early on abort. */
  async *verify(signal?: AbortSignal): AsyncGenerator<VerifyProgress, VerifyProgress | undefined> {
    if (!this.seeded) this.seedFromPrediction();
    let last: VerifyProgress | undefined;
    for await (const { state, steps, force, change } of settle(
      this.gpu,
      this.solver,
      this.comparer,
    )) {
      if (signal?.aborted) return undefined;
      this.show(this.solver.mean);
      const [x, y, z] = force.map((f) => f / this.area);
      last = { state, steps, change, coefficients: [x, y, z] };
      yield last;
    }
    return last;
  }

  destroy(): void {
    this.flow.destroy();
    this.sdf.destroy();
    this.earlier.destroy();
    for (const part of [this.solver, this.surrogate, this.placer, this.comparer, this.map]) {
      part.destroy();
    }
  }

  private seedFromPrediction(): void {
    const { reynolds } = this.requirePose();
    this.solver.setGeometry();
    this.solver.setViscosity(latticeViscosity({ reynolds, length: this.placement.length }));
    this.solver.seed(this.surrogate.flow);
    this.seeded = true;
  }

  private requirePose(): Pose {
    if (!this.pose) throw new Error("Choose a body and a pose first");
    return this.pose;
  }

  private show(source: GPUBuffer): void {
    this.gpu.submit((e) => {
      e.copyBufferToBuffer(source, 0, this.flow, 0, source.size);
      e.copyBufferToBuffer(this.solver.sdf, 0, this.sdf, 0, this.sdf.size);
    });
  }

  private report(coefficients: Coefficients, fields: FieldEvidence, start: number): Estimate {
    const evidence = { ...fields, dragDoubt: this.dragDoubt };
    return {
      coefficients,
      evidence,
      judgement: this.calibration && judge(this.calibration, evidence),
      area: this.area,
      milliseconds: performance.now() - start,
    };
  }
}
