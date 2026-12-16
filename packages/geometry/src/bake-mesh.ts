import type { Gpu } from "@tunnel/gpu";
import type { Mesh } from "./mesh.ts";

const BATCH = 256;

/**
 * Accumulates, over batches of triangles, the squared distance to the surface and the generalized
 * winding number (Jacobson et al.; solid angles by Van Oosterom & Strackee). The winding number
 * keeps the inside/outside test reliable on meshes with holes, overlaps or duplicate faces, which
 * is what people actually upload.
 */
export const bakeMeshShader = (n: number): string => /* wgsl */ `
struct Batch { first: u32, count: u32, pad0: u32, pad1: u32 };
@group(0) @binding(0) var<uniform> B: Batch;
@group(0) @binding(1) var<storage, read> tri: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> acc: array<vec2<f32>>;

fn dot2(v: vec3<f32>) -> f32 { return dot(v, v); }
fn edge(e: vec3<f32>, p: vec3<f32>) -> f32 {
  return dot2(e * clamp(dot(e, p) / max(dot2(e), 1e-20), 0.0, 1.0) - p);
}

fn distance2(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>, c: vec3<f32>) -> f32 {
  let ba = b - a; let cb = c - b; let ac = a - c;
  let pa = p - a; let pb = p - b; let pc = p - c;
  let nor = cross(ba, ac);
  let inside = sign(dot(cross(ba, nor), pa)) + sign(dot(cross(cb, nor), pb)) + sign(dot(cross(ac, nor), pc));
  if (inside < 2.0 || dot2(nor) < 1e-20) {
    return min(min(edge(ba, pa), edge(cb, pb)), edge(ac, pc));
  }
  let h = dot(nor, pa);
  return h * h / dot2(nor);
}

fn solidAngle(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>) -> f32 {
  let la = length(a); let lb = length(b); let lc = length(c);
  let num = dot(a, cross(b, c));
  let den = la * lb * lc + dot(a, b) * lc + dot(b, c) * la + dot(c, a) * lb;
  if (abs(num) < 1e-12 && abs(den) < 1e-12) { return 0.0; }
  return 2.0 * atan2(num, den);
}

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let id = gid.x + ${n}u * (gid.y + ${n}u * gid.z);
  let p = (vec3<f32>(gid) + 0.5) * ${(2 / n).toFixed(8)} - 1.0;
  var best = 1e9;
  var angle = 0.0;
  if (B.first > 0u) { best = acc[id].x; angle = acc[id].y; }
  for (var t = B.first; t < B.first + B.count; t++) {
    let a = tri[3u * t].xyz; let b = tri[3u * t + 1u].xyz; let c = tri[3u * t + 2u].xyz;
    best = min(best, distance2(p, a, b, c));
    angle += solidAngle(a - p, b - p, c - p);
  }
  acc[id] = vec2<f32>(best, angle);
}`;

/** Signed distances on an n³ grid over [-1,1]³, in the mesh's own units, negative inside. */
export async function bakeMesh(gpu: Gpu, mesh: Mesh, n: number): Promise<Float32Array> {
  const count = mesh.indices.length / 3;
  const data = new Float32Array(count * 12);
  for (let i = 0; i < mesh.indices.length; i++) {
    const v = mesh.indices[i] * 3;
    data.set(mesh.positions.subarray(v, v + 3), i * 4);
  }
  const kernel = await gpu.kernel("geometry.bake", bakeMeshShader(n));
  const triangles = gpu.storage("bake.triangles", data.byteLength);
  const acc = gpu.storage("bake.acc", n ** 3 * 8);
  const uniforms: GPUBuffer[] = [];
  gpu.write(triangles, data);
  for (let first = 0; first < count; first += BATCH) {
    const uniform = gpu.uniform("bake.batch", 16);
    uniforms.push(uniform);
    gpu.write(uniform, Uint32Array.of(first, Math.min(BATCH, count - first), 0, 0));
    const bind = kernel.bind(uniform, triangles, acc);
    gpu.submit((e) => {
      const pass = e.beginComputePass();
      pass.setPipeline(kernel.pipeline);
      pass.setBindGroup(0, bind);
      pass.dispatchWorkgroups(n / 4, n / 4, n / 4);
      pass.end();
    });
  }
  const raw = await gpu.readF32(acc);
  for (const b of [triangles, acc, ...uniforms]) b.destroy();
  return Float32Array.from({ length: n ** 3 }, (_, i) => {
    const d = Math.sqrt(raw[2 * i]);
    // Meshes with inverted faces wind the other way, so only the magnitude matters.
    return Math.abs(raw[2 * i + 1]) > 2 * Math.PI ? -d : d;
  });
}
