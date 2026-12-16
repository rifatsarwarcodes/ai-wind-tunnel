import type { Gpu, Kernel } from "@tunnel/gpu";
import { cells, type Grid } from "./tunnel.ts";

/** Root-mean-square difference over fluid cells, relative to inlet speed and dynamic pressure. */
export interface FieldDistance {
  velocity: number;
  pressure: number;
}

const shader = (g: Grid): string => /* wgsl */ `
@group(0) @binding(0) var<storage, read> a: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> b: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> sdf: array<f32>;
@group(0) @binding(3) var<storage, read_write> rows: array<vec4<f32>>;
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let row = gid.x + ${g.ny}u * gid.y;
  var sum = vec4<f32>(0.0);
  for (var x = 0u; x < ${g.nx}u; x++) {
    let id = x + ${g.nx}u * row;
    if (sdf[id] <= 0.0) { continue; }
    let d = a[id] - b[id];
    sum += vec4<f32>(dot(d.xyz, d.xyz), d.w * d.w, 1.0, 0.0);
  }
  rows[row] = sum;
}`;

/** Measures how far apart two flow fields are without reading them back. */
export class FieldComparer {
  private readonly gpu: Gpu;
  private readonly grid: Grid;
  private readonly kernel: Kernel;
  private readonly rows: GPUBuffer;

  static async create(gpu: Gpu, grid: Grid): Promise<FieldComparer> {
    return new FieldComparer(gpu, grid, await gpu.kernel("field.compare", shader(grid)));
  }

  private constructor(gpu: Gpu, grid: Grid, kernel: Kernel) {
    this.gpu = gpu;
    this.grid = grid;
    this.kernel = kernel;
    this.rows = gpu.storage("compare.rows", (cells(grid) / grid.nx) * 16);
  }

  async distance(a: GPUBuffer, b: GPUBuffer, sdf: GPUBuffer): Promise<FieldDistance> {
    const bind = this.kernel.bind(a, b, sdf, this.rows);
    this.gpu.submit((e) => {
      const pass = e.beginComputePass();
      pass.setPipeline(this.kernel.pipeline);
      pass.setBindGroup(0, bind);
      pass.dispatchWorkgroups(this.grid.ny / 8, this.grid.nz / 8);
      pass.end();
    });
    const rows = await this.gpu.readF32(this.rows);
    let [velocity, pressure, count] = [0, 0, 0];
    for (let i = 0; i < rows.length; i += 4) {
      velocity += rows[i];
      pressure += rows[i + 1];
      count += rows[i + 2];
    }
    return { velocity: Math.sqrt(velocity / count), pressure: Math.sqrt(pressure / count) };
  }

  destroy(): void {
    this.rows.destroy();
  }
}
