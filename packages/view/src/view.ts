import type { Gpu, Kernel } from "@tunnel/gpu";
import { type Camera, orbit, type Viewport } from "./camera.ts";
import {
  bodyShader,
  type Dims,
  easeShader,
  FRAME_BYTES,
  roomShader,
  sliceShader,
  THREAD_COUNT,
  THREADS,
  threadShader,
  traceShader,
} from "./shaders.ts";

export type SliceField = "none" | "speed" | "pressure" | "doubt";

export interface Scene {
  camera: Camera;
  /** Where the body sits, in cells. */
  center: readonly number[];
  /** Cells per body unit and bounding radius in cells. */
  scale: number;
  radius: number;
  /** Row-major body-to-tunnel rotation. */
  rotation: ArrayLike<number>;
  /** Multiplies local doubt into a bound on the error; zero once the flow has been solved. */
  doubtScale: number;
  pressure: boolean;
  slice: SliceField;
  /** Freezes travelling waves and easing, for people who prefer reduced motion. */
  still: boolean;
}

const SLICES: readonly SliceField[] = ["none", "speed", "pressure", "doubt"];
const SAMPLES = 4;
const DEPTH: GPUTextureFormat = "depth24plus";

interface Draw {
  pipeline: GPURenderPipeline;
  bind: GPUBindGroup;
}

/**
 * Draws the tunnel straight from simulation buffers. Nothing is read back, so the picture is always
 * the exact field the numbers come from.
 */
export class TunnelView {
  private readonly gpu: Gpu;
  private readonly context: GPUCanvasContext;
  private readonly canvas: HTMLCanvasElement | OffscreenCanvas;
  private readonly grid: Dims;
  private readonly frame: GPUBuffer;
  private readonly pose: GPUBuffer;
  private readonly owned: GPUBuffer[];
  private readonly ease: { kernel: Kernel; bind: GPUBindGroup };
  private readonly trace: { kernel: Kernel; bind: GPUBindGroup };
  private readonly draws: Record<"body" | "room" | "slice" | "threads", Draw>;
  private mesh?: { vertices: GPUBuffer; indices: GPUBuffer; count: number };
  private targets?: { color: GPUTexture; depth: GPUTexture };
  private doubtScale = 0;
  private fresh = true;

  static async create(
    gpu: Gpu,
    canvas: HTMLCanvasElement | OffscreenCanvas,
    grid: Dims,
    fields: { flow: GPUBuffer; doubt: GPUBuffer; sdf: GPUBuffer },
  ): Promise<TunnelView> {
    const [ease, trace] = await Promise.all([
      gpu.kernel("view.ease", easeShader(grid)),
      gpu.kernel("view.trace", traceShader(grid)),
    ]);
    return new TunnelView(gpu, canvas, grid, fields, ease, trace);
  }

  private constructor(
    gpu: Gpu,
    canvas: HTMLCanvasElement | OffscreenCanvas,
    grid: Dims,
    { flow, doubt, sdf }: { flow: GPUBuffer; doubt: GPUBuffer; sdf: GPUBuffer },
    ease: Kernel,
    trace: Kernel,
  ) {
    this.gpu = gpu;
    this.canvas = canvas;
    this.grid = grid;
    const context = canvas.getContext("webgpu") as GPUCanvasContext | null;
    if (!context) throw new Error("The canvas cannot be used with WebGPU");
    this.context = context;
    const format = navigator.gpu.getPreferredCanvasFormat();
    context.configure({ device: gpu.device, format, alphaMode: "premultiplied" });

    const cells = grid.nx * grid.ny * grid.nz;
    this.frame = gpu.uniform("view.frame", FRAME_BYTES);
    this.pose = gpu.uniform("view.pose", 48);
    const shownFlow = gpu.storage("view.flow", cells * 16);
    const shownDoubt = gpu.storage("view.doubt", cells * 4);
    const points = gpu.storage("view.points", THREAD_COUNT * THREADS.points * 16);
    const frayed = gpu.storage("view.frayed", THREAD_COUNT * THREADS.points * 4);
    this.owned = [this.frame, this.pose, shownFlow, shownDoubt, points, frayed];
    this.ease = {
      kernel: ease,
      bind: ease.bind(this.frame, flow, doubt, shownFlow, shownDoubt),
    };
    this.trace = {
      kernel: trace,
      bind: trace.bind(this.frame, shownFlow, shownDoubt, sdf, points, frayed),
    };
    this.draws = {
      body: this.draw("body", bodyShader(grid), format, [shownFlow, sdf, this.pose], {
        topology: "triangle-list",
        solid: true,
        vertex: true,
      }),
      room: this.draw("room", roomShader(grid), format, [], { topology: "line-list" }),
      slice: this.draw("slice", sliceShader(grid), format, [shownFlow, shownDoubt, sdf], {
        topology: "triangle-strip",
      }),
      threads: this.draw("threads", threadShader(grid), format, [points, frayed], {
        topology: "triangle-strip",
      }),
    };
  }

  /** Replaces the drawn body. Positions are in body units. */
  setMesh(positions: Float32Array, indices: Uint32Array): void {
    this.mesh?.vertices.destroy();
    this.mesh?.indices.destroy();
    const data = withNormals(positions, indices);
    const vertices = this.gpu.storage("view.vertices", data.byteLength, GPUBufferUsage.VERTEX);
    const index = this.gpu.storage("view.indices", indices.byteLength, GPUBufferUsage.INDEX);
    this.gpu.write(vertices, data);
    this.gpu.write(index, indices);
    this.mesh = { vertices, indices: index, count: indices.length };
    this.fresh = true;
  }

  viewport(camera: Camera): Viewport {
    return orbit(camera, this.canvas.width / Math.max(1, this.canvas.height));
  }

  render(scene: Scene, seconds: number, pixelRatio: number): void {
    const { width, height } = this.canvas;
    if (width === 0 || height === 0) return;
    const { color, depth } = this.resize(width, height);
    const view = this.viewport(scene.camera);
    // A new body appears at once; a new result for the same body is eased in.
    const rate = this.fresh || scene.still ? 1 : 0.16;
    this.doubtScale += (scene.doubtScale - this.doubtScale) * rate;
    this.fresh = false;
    const frame = new Float32Array(FRAME_BYTES / 4);
    frame.set(view.matrix);
    frame.set([...view.eye, 0], 16);
    frame.set([width, height, pixelRatio, scene.still ? 0 : seconds], 20);
    frame.set([...scene.center, scene.radius], 24);
    frame.set([9, scene.pressure ? 1 : 0, SLICES.indexOf(scene.slice), this.doubtScale], 28);
    frame.set([rate], 32);
    this.gpu.write(this.frame, frame);
    const r = scene.rotation;
    this.gpu.write(
      this.pose,
      Float32Array.of(r[0], r[1], r[2], scene.scale, r[3], r[4], r[5], 0, r[6], r[7], r[8], 0),
    );

    this.gpu.submit((e) => {
      const compute = e.beginComputePass();
      compute.setPipeline(this.ease.kernel.pipeline);
      compute.setBindGroup(0, this.ease.bind);
      compute.dispatchWorkgroups(Math.ceil(this.grid.nx / 64), this.grid.ny, this.grid.nz);
      compute.setPipeline(this.trace.kernel.pipeline);
      compute.setBindGroup(0, this.trace.bind);
      compute.dispatchWorkgroups(Math.ceil(THREAD_COUNT / 8));
      compute.end();

      const pass = e.beginRenderPass({
        colorAttachments: [
          {
            view: color.createView(),
            resolveTarget: this.context.getCurrentTexture().createView(),
            clearValue: { r: 0, g: 0, b: 0, a: 0 },
            loadOp: "clear",
            storeOp: "discard",
          },
        ],
        depthStencilAttachment: {
          view: depth.createView(),
          depthClearValue: 1,
          depthLoadOp: "clear",
          depthStoreOp: "discard",
        },
      });
      const use = ({ pipeline, bind }: Draw): void => {
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, bind);
      };
      if (this.mesh) {
        use(this.draws.body);
        pass.setVertexBuffer(0, this.mesh.vertices);
        pass.setIndexBuffer(this.mesh.indices, "uint32");
        pass.drawIndexed(this.mesh.count);
      }
      use(this.draws.room);
      pass.draw(24 + 2 * (this.grid.nx / 8 - 1));
      if (scene.slice !== "none") {
        use(this.draws.slice);
        pass.draw(4);
      }
      use(this.draws.threads);
      pass.draw(THREADS.points * 2, THREAD_COUNT);
      pass.end();
    });
  }

  destroy(): void {
    for (const b of this.owned) b.destroy();
    this.mesh?.vertices.destroy();
    this.mesh?.indices.destroy();
    this.targets?.color.destroy();
    this.targets?.depth.destroy();
    this.context.unconfigure();
  }

  private resize(width: number, height: number): { color: GPUTexture; depth: GPUTexture } {
    if (this.targets?.color.width === width && this.targets.color.height === height) {
      return this.targets;
    }
    this.targets?.color.destroy();
    this.targets?.depth.destroy();
    const texture = (format: GPUTextureFormat): GPUTexture =>
      this.gpu.device.createTexture({
        size: [width, height],
        format,
        sampleCount: SAMPLES,
        usage: GPUTextureUsage.RENDER_ATTACHMENT,
      });
    const format = navigator.gpu.getPreferredCanvasFormat();
    this.targets = { color: texture(format), depth: texture(DEPTH) };
    return this.targets;
  }

  private draw(
    label: string,
    code: string,
    format: GPUTextureFormat,
    resources: GPUBuffer[],
    options: { topology: GPUPrimitiveTopology; solid?: boolean; vertex?: boolean },
  ): Draw {
    const { device } = this.gpu;
    const module = device.createShaderModule({ label, code });
    const over: GPUBlendComponent = { srcFactor: "one", dstFactor: "one-minus-src-alpha" };
    const pipeline = device.createRenderPipeline({
      label,
      layout: "auto",
      vertex: {
        module,
        buffers: options.vertex
          ? [
              {
                arrayStride: 24,
                attributes: [
                  { shaderLocation: 0, offset: 0, format: "float32x3" },
                  { shaderLocation: 1, offset: 12, format: "float32x3" },
                ],
              },
            ]
          : [],
      },
      fragment: {
        module,
        targets: [{ format, blend: options.solid ? undefined : { color: over, alpha: over } }],
      },
      primitive: { topology: options.topology },
      depthStencil: {
        format: DEPTH,
        depthCompare: "less-equal",
        depthWriteEnabled: options.solid === true,
      },
      multisample: { count: SAMPLES },
    });
    const bind = device.createBindGroup({
      label,
      layout: pipeline.getBindGroupLayout(0),
      entries: [this.frame, ...resources].map((buffer, binding) => ({
        binding,
        resource: { buffer },
      })),
    });
    return { pipeline, bind };
  }
}

/** Interleaves positions with area-weighted vertex normals. */
function withNormals(positions: Float32Array, indices: Uint32Array): Float32Array {
  const normals = new Float32Array(positions.length);
  for (let t = 0; t < indices.length; t += 3) {
    const [a, b, c] = [indices[t] * 3, indices[t + 1] * 3, indices[t + 2] * 3];
    const u = [0, 1, 2].map((k) => positions[b + k] - positions[a + k]);
    const v = [0, 1, 2].map((k) => positions[c + k] - positions[a + k]);
    for (let k = 0; k < 3; k++) {
      const n = u[(k + 1) % 3] * v[(k + 2) % 3] - u[(k + 2) % 3] * v[(k + 1) % 3];
      normals[a + k] += n;
      normals[b + k] += n;
      normals[c + k] += n;
    }
  }
  const out = new Float32Array(positions.length * 2);
  for (let i = 0; i < positions.length; i += 3) {
    out.set(positions.subarray(i, i + 3), i * 2);
    out.set(normals.subarray(i, i + 3), i * 2 + 3);
  }
  return out;
}
