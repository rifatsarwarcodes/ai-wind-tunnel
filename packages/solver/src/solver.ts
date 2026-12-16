import type { Gpu, Kernel } from "@tunnel/gpu";
import {
  classifyShader,
  FORCE_SCALE,
  forceShader,
  sampleShader,
  seedShader,
  stepShader,
} from "./shaders.ts";
import { cells, type Grid, U_INLET } from "./tunnel.ts";

/** Force on the body in units of dynamic pressure times cell area, i.e. Cd * area in cells². */
export type ForceSample = readonly [x: number, y: number, z: number];

/** Most samples a single call can record. */
const SLOTS = 64;
const PARAM_BYTES = 16;
/** Steps handed to the GPU at a time. Short bursts let a page keep drawing while the solver runs. */
const BURST = 40;

interface Kernels {
  classify: Kernel;
  step: Kernel;
  seed: Kernel;
  sample: Kernel;
  force: Kernel;
}

/**
 * A D3Q19 lattice Boltzmann solver with regularized collisions.
 *
 * The same class produces the training data, audits predictions and runs verifications.
 */
export class Solver {
  readonly grid: Grid;
  /** Signed distance to the body in cells, negative inside. Write it, then call `setGeometry`. */
  readonly sdf: GPUBuffer;
  /** Running mean of (velocity / inlet speed, pressure coefficient). */
  readonly mean: GPUBuffer;
  steps = 0;

  private readonly gpu: Gpu;
  private readonly kernels: Kernels;
  private readonly mask: GPUBuffer;
  private readonly f: [GPUBuffer, GPUBuffer];
  private readonly params: GPUBuffer;
  private readonly slotParams: GPUBuffer;
  private readonly history: GPUBuffer;
  private readonly stepBind: [GPUBindGroup, GPUBindGroup];
  private readonly classifyBind: GPUBindGroup;
  private readonly slotStride: number;
  private readonly slotBind: Record<"sample" | "force", GPUBindGroup>[][];
  private omega = 1;
  private samples = 0;
  private front: 0 | 1 = 0;

  static async create(gpu: Gpu, grid: Grid): Promise<Solver> {
    if (grid.nx % 64 !== 0) throw new Error("nx must be a multiple of 64");
    const [classify, step, seed, sample, force] = await Promise.all([
      gpu.kernel("lbm.classify", classifyShader(grid)),
      gpu.kernel("lbm.step", stepShader(grid)),
      gpu.kernel("lbm.seed", seedShader(grid)),
      gpu.kernel("lbm.sample", sampleShader(grid)),
      gpu.kernel("lbm.force", forceShader(grid)),
    ]);
    return new Solver(gpu, grid, { classify, step, seed, sample, force });
  }

  private constructor(gpu: Gpu, grid: Grid, kernels: Kernels) {
    this.gpu = gpu;
    this.grid = grid;
    this.kernels = kernels;
    const n = cells(grid);
    this.sdf = gpu.storage("lbm.sdf", n * 4);
    this.mask = gpu.storage("lbm.mask", n * 4);
    this.mean = gpu.storage("lbm.mean", n * 16);
    this.f = [gpu.storage("lbm.f0", n * 19 * 4), gpu.storage("lbm.f1", n * 19 * 4)];
    this.params = gpu.uniform("lbm.params", PARAM_BYTES);
    this.history = gpu.storage("lbm.history", SLOTS * 16);
    this.slotStride = Math.max(PARAM_BYTES, gpu.device.limits.minUniformBufferOffsetAlignment);
    this.slotParams = gpu.uniform("lbm.slotParams", this.slotStride * SLOTS);

    const [a, b] = this.f;
    this.classifyBind = kernels.classify.bind(this.sdf, this.mask);
    this.stepBind = [
      kernels.step.bind(this.params, a, b, this.mask, this.sdf),
      kernels.step.bind(this.params, b, a, this.mask, this.sdf),
    ];
    this.slotBind = Array.from({ length: SLOTS }, (_, slot) => {
      const params = {
        buffer: this.slotParams,
        offset: slot * this.slotStride,
        size: PARAM_BYTES,
      };
      return this.f.map((f) => ({
        sample: kernels.sample.bind(params, f, this.mask, this.mean),
        force: kernels.force.bind(params, f, this.mask, this.sdf, this.history),
      }));
    });
  }

  /** Re-reads `sdf`. Call after changing the shape and before `seed`. */
  setGeometry(): void {
    this.gpu.submit((e) => this.dispatch(e, this.kernels.classify, this.classifyBind));
  }

  /** Viscosity in lattice units; see `latticeViscosity`. */
  setViscosity(nu: number): void {
    this.omega = 1 / (3 * nu + 0.5);
    this.gpu.write(this.params, this.packParams(0, 0));
  }

  /** Starts from `field`, laid out like `mean`. Requires geometry and viscosity to be set. */
  seed(field: GPUBuffer): void {
    const bind = this.kernels.seed.bind(this.params, field, this.mask, this.f[0]);
    this.gpu.submit((e) => this.dispatch(e, this.kernels.seed, bind));
    this.front = 0;
    this.steps = 0;
    this.resetMean();
  }

  /** Starts from undisturbed flow, the conventional cold start. */
  seedUniform(): void {
    const n = cells(this.grid);
    const data = new Float32Array(n * 4);
    for (let i = 0; i < n; i++) data[i * 4] = 1;
    const field = this.gpu.storage("lbm.uniform", data.byteLength);
    this.gpu.write(field, data);
    this.seed(field);
    this.gpu.idle().then(() => field.destroy());
  }

  /** Advances the flow without measuring anything. */
  async advance(steps: number): Promise<void> {
    for (let left = steps; left > 0; left -= BURST) {
      this.gpu.submit((e) => {
        const pass = e.beginComputePass();
        this.recordSteps(pass, Math.min(BURST, left));
        pass.end();
      });
      await this.gpu.idle();
    }
  }

  /** Alternates `every` steps with one measurement, `count` times. Returns the measured forces. */
  async advanceSampled(count: number, every: number): Promise<ForceSample[]> {
    if (count > SLOTS) throw new Error(`At most ${SLOTS} samples per call`);
    const { device } = this.gpu;
    const params = new Uint8Array(this.slotStride * count);
    for (let slot = 0; slot < count; slot++) {
      const packed = this.packParams(1 / (this.samples + slot + 1), slot);
      params.set(new Uint8Array(packed.buffer), slot * this.slotStride);
    }
    this.samples += count;
    this.gpu.write(this.slotParams, params);
    let queued = 0;
    for (let slot = 0; slot < count; slot++) {
      const encoder = device.createCommandEncoder();
      if (slot === 0) encoder.clearBuffer(this.history);
      const pass = encoder.beginComputePass();
      this.recordSteps(pass, every);
      const { sample, force } = this.slotBind[slot][this.front];
      this.run(pass, this.kernels.sample, sample);
      this.run(pass, this.kernels.force, force);
      pass.end();
      device.queue.submit([encoder.finish()]);
      queued += every;
      if (queued >= BURST) {
        await this.gpu.idle();
        queued = 0;
      }
    }
    return this.readForces(count);
  }

  private async readForces(count: number): Promise<ForceSample[]> {
    const raw = new Int32Array(await this.gpu.read(this.history, 0, count * 16));
    const unit = 1 / (FORCE_SCALE * 0.5 * U_INLET * U_INLET);
    return Array.from({ length: count }, (_, i) => [
      raw[i * 4] * unit,
      raw[i * 4 + 1] * unit,
      raw[i * 4 + 2] * unit,
    ]);
  }

  /** The next sample replaces `mean` instead of being averaged into it. */
  resetMean(): void {
    this.samples = 0;
  }

  destroy(): void {
    for (const b of [
      this.sdf,
      this.mask,
      this.mean,
      ...this.f,
      this.params,
      this.slotParams,
      this.history,
    ]) {
      b.destroy();
    }
  }

  private recordSteps(pass: GPUComputePassEncoder, steps: number): void {
    for (let s = 0; s < steps; s++) {
      this.run(pass, this.kernels.step, this.stepBind[this.front]);
      this.front = this.front === 0 ? 1 : 0;
    }
    this.steps += steps;
  }

  private dispatch(e: GPUCommandEncoder, kernel: Kernel, bind: GPUBindGroup): void {
    const pass = e.beginComputePass();
    this.run(pass, kernel, bind);
    pass.end();
  }

  private run(pass: GPUComputePassEncoder, kernel: Kernel, bind: GPUBindGroup): void {
    pass.setPipeline(kernel.pipeline);
    pass.setBindGroup(0, bind);
    pass.dispatchWorkgroups(this.grid.nx / 64, this.grid.ny, this.grid.nz);
  }

  private packParams(weight: number, slot: number): Uint32Array {
    const buffer = new ArrayBuffer(PARAM_BYTES);
    new Float32Array(buffer).set([this.omega, U_INLET, weight]);
    const words = new Uint32Array(buffer);
    words[3] = slot;
    return words;
  }
}
