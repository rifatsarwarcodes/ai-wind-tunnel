import type { Gpu, Kernel } from "@tunnel/gpu";
import { BODY_RES, type Body, type Placement } from "./body.ts";
import type { Mat3 } from "./rotation.ts";

interface Dimensions {
  nx: number;
  ny: number;
  nz: number;
}

const common = (g: Dimensions): string => /* wgsl */ `
const NX = ${g.nx}u; const NY = ${g.ny}u; const NZ = ${g.nz}u;
`;

const placeShader = (g: Dimensions, center: readonly number[]): string => /* wgsl */ `
${common(g)}
const R = ${BODY_RES};
struct Pose { r0: vec4<f32>, r1: vec4<f32>, r2: vec4<f32> };  // rows of body->tunnel; r0.w = scale
@group(0) @binding(0) var<uniform> pose: Pose;
@group(0) @binding(1) var<storage, read> body: array<f32>;
@group(0) @binding(2) var<storage, read_write> sdf: array<f32>;

fn at(p: vec3<i32>) -> f32 { return body[u32(p.x + R * (p.y + R * p.z))]; }

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= NX) { return; }
  let d = (vec3<f32>(gid) + 0.5 - vec3<f32>(${center.map((c) => c.toFixed(1)).join(", ")})) / pose.r0.w;
  let b = pose.r0.xyz * d.x + pose.r1.xyz * d.y + pose.r2.xyz * d.z;
  let g = (b + 1.0) * 0.5 * f32(R) - 0.5;
  let c = clamp(g, vec3<f32>(0.0), vec3<f32>(f32(R) - 1.001));
  let i = vec3<i32>(floor(c));
  let t = c - floor(c);
  let e = vec2<i32>(0, 1);
  let lo = mix(mix(at(i), at(i + e.yxx), t.x), mix(at(i + e.xyx), at(i + e.yyx), t.x), t.y);
  let hi = mix(mix(at(i + e.xxy), at(i + e.yxy), t.x), mix(at(i + e.xyy), at(i + e.yyy), t.x), t.y);
  let outside = length(g - c) * 2.0 / f32(R);
  sdf[gid.x + NX * (gid.y + NY * gid.z)] = (mix(lo, hi, t.z) + outside) * pose.r0.w;
}`;

/** Smallest distance along each streamwise column, from which the silhouette is measured. */
const silhouetteShader = (g: Dimensions): string => /* wgsl */ `
${common(g)}
@group(0) @binding(0) var<storage, read> sdf: array<f32>;
@group(0) @binding(1) var<storage, read_write> column: array<f32>;
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  var best = 1e9;
  for (var x = 0u; x < NX; x++) { best = min(best, sdf[x + NX * (gid.x + NY * gid.y)]); }
  column[gid.x + NY * gid.y] = best;
}`;

/** Puts a body into the tunnel at any attitude by resampling its canonical field on the GPU. */
export class BodyPlacer {
  private readonly gpu: Gpu;
  private readonly grid: Dimensions;
  private readonly place: Kernel;
  private readonly silhouette: Kernel;
  private readonly pose: GPUBuffer;
  private readonly body: GPUBuffer;
  private readonly column: GPUBuffer;

  static async create(gpu: Gpu, grid: Dimensions, center: readonly number[]): Promise<BodyPlacer> {
    const [place, silhouette] = await Promise.all([
      gpu.kernel("geometry.place", placeShader(grid, center)),
      gpu.kernel("geometry.silhouette", silhouetteShader(grid)),
    ]);
    return new BodyPlacer(gpu, grid, place, silhouette);
  }

  private constructor(gpu: Gpu, grid: Dimensions, place: Kernel, silhouette: Kernel) {
    this.gpu = gpu;
    this.grid = grid;
    this.place = place;
    this.silhouette = silhouette;
    this.pose = gpu.uniform("place.pose", 48);
    this.body = gpu.storage("place.body", BODY_RES ** 3 * 4);
    this.column = gpu.storage("place.column", grid.ny * grid.nz * 4);
  }

  setBody(body: Body): void {
    this.gpu.write(this.body, body.sdf);
  }

  /** Writes the tunnel-frame distance field, in cells, into `target`. */
  write(target: GPUBuffer, placement: Placement, r: Mat3): void {
    const { nx, ny, nz } = this.grid;
    this.gpu.write(
      this.pose,
      Float32Array.of(r[0], r[1], r[2], placement.scale, r[3], r[4], r[5], 0, r[6], r[7], r[8], 0),
    );
    const bind = this.place.bind(this.pose, this.body, target);
    const measure = this.silhouette.bind(target, this.column);
    this.gpu.submit((e) => {
      const pass = e.beginComputePass();
      pass.setPipeline(this.place.pipeline);
      pass.setBindGroup(0, bind);
      pass.dispatchWorkgroups(Math.ceil(nx / 64), ny, nz);
      pass.setPipeline(this.silhouette.pipeline);
      pass.setBindGroup(0, measure);
      pass.dispatchWorkgroups(Math.ceil(ny / 8), Math.ceil(nz / 8));
      pass.end();
    });
  }

  /** Frontal area in cells² for the last `write`, resolved well below one cell at the edges. */
  async frontalArea(): Promise<number> {
    const column = await this.gpu.readF32(this.column);
    return column.reduce((s, d) => s + Math.min(1, Math.max(0, 0.5 - d)), 0);
  }

  destroy(): void {
    for (const b of [this.pose, this.body, this.column]) b.destroy();
  }
}
