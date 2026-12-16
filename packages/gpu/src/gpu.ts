/**
 * A thin layer over WebGPU shared by the solver, the neural runtime and the renderer.
 *
 * Everything numerical runs on one `GPUDevice`, so a predicted field can be handed to the solver
 * or drawn on screen without ever leaving GPU memory.
 */

export interface GpuInfo {
  vendor: string;
  architecture: string;
  description: string;
}

export interface Kernel {
  readonly pipeline: GPUComputePipeline;
  /** Binds resources in declaration order to `@group(0) @binding(0..n)`. */
  bind(...resources: (GPUBuffer | GPUBindingResource)[]): GPUBindGroup;
}

const isBuffer = (r: GPUBuffer | GPUBindingResource): r is GPUBuffer =>
  typeof (r as GPUBuffer).mapAsync === "function";

export class Gpu {
  readonly device: GPUDevice;
  readonly info: GpuInfo;
  /** Whether shaders may use 16-bit floats, which roughly triples neural network speed. */
  readonly half: boolean;
  /** Resolves when the device is lost for a reason other than an explicit `destroy()`. */
  readonly lost: Promise<string>;

  constructor(device: GPUDevice, info: GpuInfo) {
    this.device = device;
    this.info = info;
    this.half = device.features.has("shader-f16");
    this.lost = new Promise((resolve) => {
      device.lost.then((l) => {
        if (l.reason !== "destroyed") resolve(l.message);
      });
    });
  }

  /** Allocates a zero-initialised storage buffer that can also be copied from and to. */
  storage(label: string, bytes: number, extra: GPUBufferUsageFlags = 0): GPUBuffer {
    return this.device.createBuffer({
      label,
      size: Math.max(16, Math.ceil(bytes / 4) * 4),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST | extra,
    });
  }

  uniform(label: string, bytes: number): GPUBuffer {
    return this.device.createBuffer({
      label,
      size: Math.ceil(bytes / 16) * 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
  }

  write(buffer: GPUBuffer, data: ArrayBufferView, offset = 0): void {
    this.device.queue.writeBuffer(
      buffer,
      offset,
      data.buffer as ArrayBuffer,
      data.byteOffset,
      data.byteLength,
    );
  }

  /**
   * Compiles a compute kernel. Shader errors are surfaced with the offending source line instead
   * of WebGPU's default behaviour of failing silently at submit time.
   */
  async kernel(
    label: string,
    code: string,
    entryPoint = "main",
    constants?: Record<string, number>,
  ): Promise<Kernel> {
    const module = this.device.createShaderModule({ label, code });
    const { messages } = await module.getCompilationInfo();
    const errors = messages.filter((m) => m.type === "error");
    if (errors.length > 0) {
      const lines = code.split("\n");
      const report = errors.map((e) => `  ${e.lineNum}: ${e.message}\n    ${lines[e.lineNum - 1]}`);
      throw new Error(`Shader "${label}" failed to compile\n${report.join("\n")}`);
    }
    const pipeline = await this.device.createComputePipelineAsync({
      label,
      layout: "auto",
      compute: { module, entryPoint, constants },
    });
    return {
      pipeline,
      bind: (...resources) =>
        this.device.createBindGroup({
          label,
          layout: pipeline.getBindGroupLayout(0),
          entries: resources.map((r, binding) => ({
            binding,
            resource: isBuffer(r) ? { buffer: r } : r,
          })),
        }),
    };
  }

  /** Records and submits one command buffer. */
  submit(record: (encoder: GPUCommandEncoder) => void): void {
    const encoder = this.device.createCommandEncoder();
    record(encoder);
    this.device.queue.submit([encoder.finish()]);
  }

  /** Copies a buffer (or a byte range of it) back to the CPU. */
  async read(buffer: GPUBuffer, offset = 0, bytes = buffer.size - offset): Promise<ArrayBuffer> {
    const staging = this.device.createBuffer({
      label: `read:${buffer.label}`,
      size: bytes,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    this.submit((e) => e.copyBufferToBuffer(buffer, offset, staging, 0, bytes));
    await staging.mapAsync(GPUMapMode.READ);
    const copy = staging.getMappedRange().slice(0);
    staging.unmap();
    staging.destroy();
    return copy;
  }

  async readF32(buffer: GPUBuffer, offset = 0, bytes?: number): Promise<Float32Array> {
    return new Float32Array(await this.read(buffer, offset, bytes));
  }

  idle(): Promise<undefined> {
    return this.device.queue.onSubmittedWorkDone();
  }

  destroy(): void {
    this.device.destroy();
  }
}

/**
 * Opens a device from any `GPU` entry point: `navigator.gpu` in browsers, Dawn in Node.
 * `half: false` ignores 16-bit support, to exercise the path older GPUs take.
 */
export async function requestGpu(
  entry: GPU | undefined,
  options: { half?: boolean } = {},
): Promise<Gpu> {
  if (!entry) throw new Error("WebGPU is not available in this environment");
  const adapter = await entry.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) throw new Error("No WebGPU adapter was found");
  const { limits } = adapter;
  const half = options.half !== false && adapter.features.has("shader-f16");
  const device = await adapter.requestDevice({
    requiredFeatures: half ? ["shader-f16"] : [],
    requiredLimits: {
      maxStorageBufferBindingSize: limits.maxStorageBufferBindingSize,
      maxBufferSize: limits.maxBufferSize,
      maxStorageBuffersPerShaderStage: Math.min(10, limits.maxStorageBuffersPerShaderStage),
    },
  });
  const { vendor, architecture, description } = adapter.info;
  return new Gpu(device, { vendor, architecture, description });
}
