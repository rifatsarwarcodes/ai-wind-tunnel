import type { Gpu, Kernel } from "@tunnel/gpu";
import { parseSafetensors, type Tensors } from "./safetensors.ts";
import {
  type ConvSpec,
  convShader,
  type Dims,
  encodeShader,
  finishShader,
  headShader,
} from "./shaders.ts";

const INPUTS = 20;
const HEAD = 48;

interface Config {
  channels: number[];
  encoder: number[];
  middle: number;
  decoder: number[];
}

/** A symmetry of the square tunnel: mirror across y, mirror across z, exchange y and z. */
export interface Symmetry {
  flipY: boolean;
  flipZ: boolean;
  swap: boolean;
}

/** Identity first; the first four already contain every mirror image. */
export const SYMMETRIES: readonly Symmetry[] = [0, 3, 5, 6, 1, 2, 4, 7].map((i) => ({
  flipY: (i & 1) !== 0,
  flipZ: (i & 2) !== 0,
  swap: (i & 4) !== 0,
}));

export interface Prediction {
  /** Force divided by dynamic pressure and frontal area, in tunnel axes. */
  coefficients: [drag: number, side: number, lift: number];
  /** Error the network expects in each (relative for drag, absolute for side and lift). */
  expected: [drag: number, side: number, lift: number];
  /** Standard deviation between symmetric views, same units. Zero for a single view. */
  disagreement: [drag: number, side: number, lift: number];
}

interface Pass {
  name: string;
  kernel: Kernel;
  bind: GPUBindGroup;
  groups: [number, number, number];
}

const half = ({ nx, ny, nz }: Dims): Dims => ({ nx: nx / 2, ny: ny / 2, nz: nz / 2 });
const silu = (x: number): number => x / (1 + Math.exp(-x));

/** Fully connected layers small enough to evaluate on the CPU. */
class Dense {
  private readonly weight: Float32Array;
  private readonly bias: Float32Array;

  constructor(tensors: Tensors, name: string) {
    this.weight = tensors.get(`${name}.weight`);
    this.bias = tensors.get(`${name}.bias`);
  }

  apply(x: ArrayLike<number>): Float32Array {
    return this.bias.map((b, o) => {
      let sum = b;
      for (let i = 0; i < x.length; i++) sum += this.weight[o * x.length + i] * x[i];
      return sum;
    });
  }
}

/**
 * Runs the trained network on the GPU. The predicted flow stays in `flow`, laid out exactly like
 * the solver's fields, so it can seed a simulation or be drawn without a copy to the CPU.
 */
export class Surrogate {
  /** Velocity over inlet speed and pressure coefficient per cell. */
  readonly flow: GPUBuffer;
  /** Per cell: expected velocity and pressure error, then disagreement between symmetric views. */
  readonly doubt: GPUBuffer;
  readonly metadata: Readonly<Record<string, string>>;

  private readonly gpu: Gpu;
  private readonly passes: Pass[] = [];
  private readonly buffers: GPUBuffer[] = [];
  private readonly symmetry: GPUBuffer[];
  private readonly views: GPUBuffer;
  private readonly biases: GPUBuffer;
  private readonly offsets: { offset: number; size: number }[] = [];
  private readonly bottom: GPUBuffer;
  private readonly bottomChannels: number;
  private readonly condition: [Dense, Dense];
  private readonly toBiases: Dense;
  private readonly force: [Dense, Dense];
  /** Passes whose bindings depend on the symmetry: first and last of the network. */
  private readonly framed: { encode: GPUBindGroup[]; head: GPUBindGroup[] };
  private readonly encodeKernel: Kernel;
  private readonly headKernel: Kernel;
  private readonly finishKernel: Kernel;
  private readonly finishBind: GPUBindGroup;
  private readonly full: Dims;

  static async create(gpu: Gpu, data: ArrayBuffer, full: Dims, sdf: GPUBuffer): Promise<Surrogate> {
    const tensors = parseSafetensors(data);
    const config: Config = JSON.parse(tensors.metadata.config);
    const specs = plan(config, full);
    // Many layers share a shape; compile each distinct kernel once.
    const compiled = new Map<string, Promise<Kernel>>();
    for (const { spec } of specs) {
      const code = convShader(spec, gpu.half);
      if (!compiled.has(code)) compiled.set(code, gpu.kernel("net.conv", code));
    }
    const kernels = await Promise.all(
      specs.map(({ spec }) => compiled.get(convShader(spec, gpu.half)) as Promise<Kernel>),
    );
    const [encode, head, finish] = await Promise.all([
      gpu.kernel("net.encode", encodeShader(full, gpu.half)),
      gpu.kernel("net.head", headShader(full, config.channels[0], gpu.half)),
      gpu.kernel("net.finish", finishShader(full)),
    ]);
    return new Surrogate(gpu, tensors, config, full, sdf, specs, kernels, encode, head, finish);
  }

  private constructor(
    gpu: Gpu,
    tensors: Tensors,
    config: Config,
    full: Dims,
    sdf: GPUBuffer,
    specs: Layer[],
    kernels: Kernel[],
    encode: Kernel,
    head: Kernel,
    finish: Kernel,
  ) {
    this.gpu = gpu;
    this.full = full;
    this.metadata = tensors.metadata;
    this.encodeKernel = encode;
    this.headKernel = head;
    this.finishKernel = finish;
    const cells = full.nx * full.ny * full.nz;
    const bytes = gpu.half ? 2 : 4;
    const buffer = (name: string, size: number): GPUBuffer => {
      const b = gpu.storage(`net.${name}`, size);
      this.buffers.push(b);
      return b;
    };
    const reals = (name: string, count: number): GPUBuffer => buffer(name, count * bytes);
    this.flow = buffer("flow", cells * 16);
    this.doubt = buffer("doubt", cells * 16);

    const input = reals("input", (cells / 8) * INPUTS);
    const state: GPUBuffer[] = [];
    const hidden: GPUBuffer[] = [];
    let level = half(full);
    for (const width of config.channels) {
      const count = level.nx * level.ny * level.nz * width;
      state.push(reals(`state${state.length}`, count));
      hidden.push(reals(`hidden${hidden.length}`, count));
      level = half(level);
    }
    this.bottom = state[state.length - 1];
    this.bottomChannels = config.channels[config.channels.length - 1];

    const align = gpu.device.limits.minStorageBufferOffsetAlignment;
    let end = 0;
    for (const outputs of [...specs.map((s) => s.spec.outputs), HEAD]) {
      this.offsets.push({ offset: end, size: outputs * bytes });
      end += Math.ceil((outputs * bytes) / align) * align;
    }
    this.biases = buffer("biases", end);

    const upload = (name: string, values: Float32Array): GPUBuffer => {
      const b = reals(name, values.length);
      gpu.write(b, this.toReal(values));
      return b;
    };
    const pick = (ref: BufferRef): GPUBuffer =>
      ref === "input" ? input : (ref[0] === "state" ? state : hidden)[ref[1]];

    specs.forEach(({ name, spec, from, to }, i) => {
      const weights = upload(name, packWeights(tensors, `layers.${name}.conv.weight`));
      const bias = { buffer: this.biases, ...this.offsets[i] };
      const resources: (GPUBuffer | GPUBindingResource)[] = [pick(from), weights, bias, pick(to)];
      if (spec.mode === "act") {
        resources.push(upload(`${name}.gain`, tensors.get(`layers.${name}.gain`)));
      }
      const { nx, ny, nz } = spec.target;
      this.passes.push({
        name,
        kernel: kernels[i],
        bind: kernels[i].bind(...resources),
        groups: [Math.ceil(nx / 4), Math.ceil(ny / 4), Math.ceil(nz / 4)],
      });
    });

    this.symmetry = SYMMETRIES.map((s, i) => {
      const u = gpu.uniform("net.symmetry", 16);
      this.buffers.push(u);
      const flags = [s.flipY, s.flipZ, s.swap, i === 0].map(Number);
      gpu.write(u, Uint32Array.from(flags));
      return u;
    });
    const headWeights = upload("head", packWeights(tensors, "layers.head.conv.weight"));
    const headBias = { buffer: this.biases, ...this.offsets[specs.length] };
    this.framed = {
      encode: this.symmetry.map((s) => encode.bind(s, sdf, input)),
      head: this.symmetry.map((s) =>
        head.bind(s, state[0], headWeights, headBias, this.flow, this.doubt),
      ),
    };
    this.views = gpu.uniform("net.views", 16);
    this.buffers.push(this.views);
    this.finishBind = finish.bind(this.views, sdf, this.flow, this.doubt);

    this.condition = [new Dense(tensors, "condition.0"), new Dense(tensors, "condition.2")];
    this.toBiases = new Dense(tensors, "biases");
    this.force = [new Dense(tensors, "force.0"), new Dense(tensors, "force.2")];
  }

  /**
   * Predicts the flow around the body currently in the distance field.
   *
   * @param cellReynolds Reynolds number divided by reference length in cells.
   * @param area Frontal area in cells².
   * @param views How many symmetric views to average, 1 to 8. One is enough while dragging; more
   *   views are more accurate and reveal where the network contradicts itself.
   */
  async predict(cellReynolds: number, area: number, views = 1): Promise<Prediction> {
    const speed = (Math.log(cellReynolds) - 1) / 1.1;
    this.writeBiases(speed);
    this.gpu.write(this.views, Float32Array.of(views, 0, 0, 0));
    const { nx, ny, nz } = this.full;
    const pooled = this.gpu.device.createBuffer({
      label: "net.pooled",
      size: this.bottom.size * views,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    for (let v = 0; v < views; v++) {
      this.gpu.submit((e) => {
        const pass = e.beginComputePass();
        const run = (kernel: Kernel, bind: GPUBindGroup, groups: [number, number, number]) => {
          pass.setPipeline(kernel.pipeline);
          pass.setBindGroup(0, bind);
          pass.dispatchWorkgroups(...groups);
        };
        run(this.encodeKernel, this.framed.encode[v], [ny / 8, nz / 8, 1]);
        for (const p of this.passes) run(p.kernel, p.bind, p.groups);
        run(this.headKernel, this.framed.head[v], [nx / 8, ny / 8, nz / 8]);
        if (v === views - 1) run(this.finishKernel, this.finishBind, [Math.ceil(nx / 64), ny, nz]);
        pass.end();
      });
      // The decoder never writes to the coarsest level, so it still holds the encoder's summary.
      this.gpu.submit((e) =>
        e.copyBufferToBuffer(this.bottom, 0, pooled, v * this.bottom.size, this.bottom.size),
      );
    }
    await pooled.mapAsync(GPUMapMode.READ);
    const raw = pooled.getMappedRange().slice(0);
    const bottoms = this.gpu.half
      ? Float32Array.from(new Float16Array(raw))
      : new Float32Array(raw);
    pooled.destroy();
    const size = (Math.log(area) - 5) / 0.5;
    const outputs = Array.from({ length: views }, (_, v) =>
      this.forces(
        bottoms.subarray((v * bottoms.length) / views, ((v + 1) * bottoms.length) / views),
        speed,
        size,
        SYMMETRIES[v],
      ),
    );
    return summarise(outputs);
  }

  destroy(): void {
    for (const b of this.buffers) b.destroy();
  }

  private writeBiases(speed: number): void {
    const h = this.condition[0].apply([speed]).map(silu);
    const all = this.toBiases.apply(this.condition[1].apply(h).map(silu));
    const bytes = this.gpu.half ? 2 : 4;
    const packed = new Float32Array(this.biases.size / bytes);
    let from = 0;
    for (const { offset, size } of this.offsets) {
      packed.set(all.subarray(from, from + size / bytes), offset / bytes);
      from += size / bytes;
    }
    this.gpu.write(this.biases, this.toReal(packed));
  }

  private toReal(values: Float32Array): Float32Array | Float16Array {
    return this.gpu.half ? Float16Array.from(values) : values;
  }

  /** Mean and peak of the normalised coarsest features, then two dense layers; returned in physical axes. */
  private forces(bottom: Float32Array, speed: number, size: number, s: Symmetry): Float32Array {
    const width = this.bottomChannels;
    const voxels = bottom.length / width;
    const x = new Float32Array(2 * width + 2);
    x.fill(Number.NEGATIVE_INFINITY, width, 2 * width);
    for (let v = 0; v < bottom.length; v += width) {
      const voxel = bottom.subarray(v, v + width);
      const scale = 1 / Math.sqrt(voxel.reduce((s, f) => s + f * f, 0) / width + 1e-6);
      for (let c = 0; c < width; c++) {
        x[c] += (voxel[c] * scale) / voxels;
        x[width + c] = Math.max(x[width + c], voxel[c] * scale);
      }
    }
    x[2 * width] = speed;
    x[2 * width + 1] = size;
    const y = this.force[1].apply(this.force[0].apply(x).map(silu));
    if (s.swap) [y[1], y[2], y[4], y[5]] = [y[2], y[1], y[5], y[4]];
    if (s.flipY) y[1] = -y[1];
    if (s.flipZ) y[2] = -y[2];
    return y;
  }
}

function summarise(outputs: Float32Array[]): Prediction {
  const mean = (i: number): number => outputs.reduce((s, o) => s + o[i], 0) / outputs.length;
  const deviation = (i: number): number => {
    const m = mean(i);
    return Math.sqrt(outputs.reduce((s, o) => s + (o[i] - m) ** 2, 0) / outputs.length);
  };
  const scale = (i: number): number => Math.exp(Math.min(2, Math.max(-6, mean(i))));
  return {
    coefficients: [Math.exp(mean(0)), mean(1), mean(2)],
    expected: [scale(3), scale(4), scale(5)],
    disagreement: [deviation(0), deviation(1), deviation(2)],
  };
}

type BufferRef = "input" | ["state" | "hidden", number];

interface Layer {
  name: string;
  spec: ConvSpec;
  from: BufferRef;
  to: BufferRef;
}

/**
 * Lists every convolution in order. Residual blocks and skip connections add onto buffers in place,
 * so each resolution level needs only two activation buffers.
 */
function plan({ channels, encoder, middle, decoder }: Config, full: Dims): Layer[] {
  const grids = [half(full)];
  while (grids.length < channels.length) grids.push(half(grids[grids.length - 1]));
  const layers: Layer[] = [];
  const add = (
    name: string,
    inputs: number,
    [source, target]: [number, number],
    kernel: 1 | 2 | 3,
    mode: ConvSpec["mode"],
    from: BufferRef,
    to: BufferRef,
  ): void => {
    const outputs = channels[target];
    const spec = { inputs, outputs, kernel, source: grids[source], target: grids[target], mode };
    layers.push({ name, spec, from, to });
  };
  const block = (name: string, l: number): void => {
    add(`${name}_a`, channels[l], [l, l], 3, "act", ["state", l], ["hidden", l]);
    add(`${name}_b`, channels[l], [l, l], 3, "add", ["hidden", l], ["state", l]);
  };
  add("stem", INPUTS, [0, 0], 3, "write", "input", ["state", 0]);
  encoder.forEach((count, l) => {
    for (let k = 0; k < count; k++) block(`enc${l}_${k}`, l);
    add(`down${l}`, channels[l], [l, l + 1], 2, "write", ["state", l], ["state", l + 1]);
  });
  for (let k = 0; k < middle; k++) block(`mid_${k}`, channels.length - 1);
  for (let l = decoder.length - 1; l >= 0; l--) {
    add(`up${l}`, channels[l + 1], [l + 1, l], 1, "add", ["state", l + 1], ["state", l]);
    for (let k = 0; k < decoder[l]; k++) block(`dec${l}_${k}`, l);
  }
  return layers;
}

/** PyTorch's [out, in, z, y, x] becomes 4x4 matrices ordered by tap, input group, output group. */
function packWeights(tensors: Tensors, name: string): Float32Array {
  const [outputs, inputs, kz, ky, kx] = tensors.shape(name);
  const taps = kz * ky * kx;
  const source = tensors.get(name);
  const packed = new Float32Array(source.length);
  for (let o = 0; o < outputs; o++) {
    for (let i = 0; i < inputs; i++) {
      const matrix = (i >> 2) * (outputs / 4) + (o >> 2);
      for (let t = 0; t < taps; t++) {
        const at = (t * (inputs / 4) * (outputs / 4) + matrix) * 16 + (i & 3) * 4 + (o & 3);
        packed[at] = source[(o * inputs + i) * taps + t];
      }
    }
  }
  return packed;
}
