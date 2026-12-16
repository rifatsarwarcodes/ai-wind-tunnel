/**
 * Compute kernels for the surrogate. Activations are stored voxel by voxel as groups of four
 * channels, so a convolution reads each neighbour's channels from consecutive memory and reduces to
 * 4x4 matrix products.
 */

export interface Dims {
  nx: number;
  ny: number;
  nz: number;
}

/** Shader-side number type of activations and weights. Everything else stays in f32. */
const reals = (half: boolean): string =>
  half
    ? "enable f16;\nalias Real = f16; alias Four = vec4<f16>; alias Block = mat4x4<f16>;"
    : "alias Real = f32; alias Four = vec4<f32>; alias Block = mat4x4<f32>;";

const dims = (name: string, d: Dims): string =>
  `const ${name} = vec3<i32>(${d.nx}, ${d.ny}, ${d.nz});`;

const symmetry = /* wgsl */ `
// One of the tunnel's eight symmetries. The network sees the mirrored or turned tunnel; results are
// mapped back, so averaging them is legitimate and their disagreement is pure model error.
struct Symmetry { flipY: u32, flipZ: u32, swap: u32, first: u32 };
fn physical(p: vec3<i32>, s: Symmetry, size: vec3<i32>) -> vec3<i32> {
  var q = p;
  if (s.swap != 0u) { q = vec3<i32>(p.x, p.z, p.y); }
  if (s.flipY != 0u) { q.y = size.y - 1 - q.y; }
  if (s.flipZ != 0u) { q.z = size.z - 1 - q.z; }
  return q;
}`;

/** Builds the 20 input channels. Mirrors `encode` in training/windtunnel/model.py. */
export const encodeShader = (full: Dims, real16: boolean): string => /* wgsl */ `
${reals(real16)}
${dims("FULL", full)}
const HALF = FULL / 2;
${symmetry}
@group(0) @binding(0) var<uniform> S: Symmetry;
@group(0) @binding(1) var<storage, read> sdf: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<Four>;

var<private> distance: array<array<f32, ${full.nx}>, 4>;
var<private> ahead: array<array<f32, ${full.nx}>, 4>;

@compute @workgroup_size(4, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let row = vec2<i32>(gid.xy);
  for (var r = 0; r < 4; r++) {
    for (var x = 0; x < FULL.x; x++) {
      let p = physical(vec3<i32>(x, row.x * 2 + (r & 1), row.y * 2 + (r >> 1)), S, FULL);
      distance[r][x] = sdf[p.x + FULL.x * (p.y + FULL.y * p.z)];
    }
    var best = 1e9;
    for (var x = FULL.x - 1; x >= 0; x--) {
      best = min(best, distance[r][x]);
      ahead[r][x] = best;
    }
  }
  var behind = vec4<f32>(1e9);
  let wy = 1.0 - abs(2.0 * (f32(row.x) + 0.5) / f32(HALF.y) - 1.0);
  let wz = 1.0 - abs(2.0 * (f32(row.y) + 0.5) / f32(HALF.z) - 1.0);
  for (var x = 0; x < HALF.x; x++) {
    var near: array<f32, 8>;
    var far: array<f32, 8>;
    var up = 0.0;
    var down = 0.0;
    for (var k = 0; k < 2; k++) {
      for (var r = 0; r < 4; r++) {
        let d = distance[r][2 * x + k];
        behind[r] = min(behind[r], d);
        near[2 * r + k] = clamp(d / 4.0, -1.0, 1.0);
        far[2 * r + k] = tanh(d / 16.0);
        up += tanh(behind[r] / 8.0) / 8.0;
        down += tanh(ahead[r][2 * x + k] / 8.0) / 8.0;
      }
    }
    let at = u32(x + HALF.x * (row.x + HALF.y * row.y)) * 5u;
    dst[at] = Four(vec4<f32>(near[0], near[1], near[2], near[3]));
    dst[at + 1u] = Four(vec4<f32>(near[4], near[5], near[6], near[7]));
    dst[at + 2u] = Four(vec4<f32>(far[0], far[1], far[2], far[3]));
    dst[at + 3u] = Four(vec4<f32>(far[4], far[5], far[6], far[7]));
    dst[at + 4u] = Four(vec4<f32>(up, down, (f32(x) + 0.5) / f32(HALF.x), min(wy, wz)));
  }
}`;

export interface ConvSpec {
  inputs: number;
  outputs: number;
  kernel: 1 | 2 | 3;
  /** Size of the input grid. */
  source: Dims;
  /** Size of the output grid: equal, halved (kernel 2) or doubled (`up`). */
  target: Dims;
  /** write: plain output; act: RMS norm, gain, SiLU; add: add onto what `dst` already holds. */
  mode: "write" | "act" | "add";
}

export const convShader = (c: ConvSpec, real16: boolean): string => {
  const [I, O] = [c.inputs / 4, c.outputs / 4];
  const upsample = c.target.nx > c.source.nx;
  const base = c.kernel === 2 ? "p * 2" : upsample ? "p / 2" : "p";
  const reach = c.kernel === 3 ? " - 1" : "";
  const store = {
    write: "dst[at + o] = acc[o];",
    add: "dst[at + o] += acc[o];",
    act: "let y = acc[o] * scale * gain[o]; dst[at + o] = y / (1.0 + exp(-y));",
  }[c.mode];
  return /* wgsl */ `
${reals(real16)}
${dims("SRC", c.source)}
${dims("DST", c.target)}
@group(0) @binding(0) var<storage, read> src: array<Four>;
@group(0) @binding(1) var<storage, read> weights: array<Block>;
@group(0) @binding(2) var<storage, read> bias: array<Four, ${O}>;
@group(0) @binding(3) var<storage, read_write> dst: array<Four>;
${c.mode === "act" ? `@group(0) @binding(4) var<storage, read> gain: array<Four, ${O}>;` : ""}

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let p = vec3<i32>(gid);
  if (any(p >= DST)) { return; }
  var acc: array<Four, ${O}>;
  for (var o = 0u; o < ${O}u; o++) { acc[o] = bias[o]; }
  let base = ${base};
  var w = 0u;
  for (var z = 0; z < ${c.kernel}; z++) {
    for (var y = 0; y < ${c.kernel}; y++) {
      for (var x = 0; x < ${c.kernel}; x++) {
        // Clamping repeats the edge cell, which is exactly a frictionless wall.
        let q = clamp(base + vec3<i32>(x, y, z)${reach}, vec3<i32>(0), SRC - 1);
        let start = u32(q.x + SRC.x * (q.y + SRC.y * q.z)) * ${I}u;
        for (var i = 0u; i < ${I}u; i++) {
          let v = src[start + i];
          for (var o = 0u; o < ${O}u; o++) { acc[o] += weights[w + o] * v; }
          w += ${O}u;
        }
      }
    }
  }
  let at = u32(p.x + DST.x * (p.y + DST.y * p.z)) * ${O}u;
  ${
    c.mode === "act"
      ? `var power = 0.0;
  for (var o = 0u; o < ${O}u; o++) { let a = vec4<f32>(acc[o]); power += dot(a, a); }
  let scale = Real(inverseSqrt(power / ${c.outputs}.0 + 1e-6));`
      : ""
  }
  for (var o = 0u; o < ${O}u; o++) { ${store} }
}`;
};

/** Last layer: 48 values per half-resolution voxel become six values for each of its eight cells. */
export const headShader = (full: Dims, inputs: number, real16: boolean): string => /* wgsl */ `
${reals(real16)}
${dims("FULL", full)}
const HALF = FULL / 2;
${symmetry}
@group(0) @binding(0) var<uniform> S: Symmetry;
@group(0) @binding(1) var<storage, read> src: array<Four>;
@group(0) @binding(2) var<storage, read> weights: array<Block>;
@group(0) @binding(3) var<storage, read> bias: array<Four, 12>;
@group(0) @binding(4) var<storage, read_write> flow: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> stats: array<vec4<f32>>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let p = vec3<i32>(gid);
  if (any(p >= HALF)) { return; }
  let start = u32(p.x + HALF.x * (p.y + HALF.y * p.z)) * ${inputs / 4}u;
  // Sums stay in f32 here: these are physical values, not activations.
  var out: array<vec4<f32>, 12>;
  for (var o = 0u; o < 12u; o++) { out[o] = vec4<f32>(bias[o]); }
  for (var i = 0u; i < ${inputs / 4}u; i++) {
    let v = src[start + i];
    for (var o = 0u; o < 12u; o++) { out[o] += vec4<f32>(weights[i * 12u + o] * v); }
  }
  for (var k = 0u; k < 8u; k++) {
    let g = k / 4u;
    let l = k % 4u;
    let cell = physical(p * 2 + vec3<i32>(i32(k & 1u), i32((k >> 1u) & 1u), i32(k >> 2u)), S, FULL);
    let id = u32(cell.x + FULL.x * (cell.y + FULL.y * cell.z));
    var f = vec4<f32>(1.0 + out[g][l], out[2u + g][l], out[4u + g][l], out[6u + g][l]);
    if (S.swap != 0u) { f = f.xzyw; }
    if (S.flipY != 0u) { f.y = -f.y; }
    if (S.flipZ != 0u) { f.z = -f.z; }
    let doubt = exp(clamp(vec2<f32>(out[8u + g][l], out[10u + g][l]), vec2<f32>(-8.0), vec2<f32>(3.0)));
    let s = vec4<f32>(dot(f.xyz, f.xyz), f.w * f.w, doubt);
    if (S.first != 0u) { flow[id] = f; stats[id] = s; }
    else { flow[id] += f; stats[id] += s; }
  }
}`;

/** Averages the symmetric views and turns their spread into a disagreement signal. */
export const finishShader = (full: Dims): string => /* wgsl */ `
@group(0) @binding(0) var<uniform> views: vec4<f32>;
@group(0) @binding(1) var<storage, read> sdf: array<f32>;
@group(0) @binding(2) var<storage, read_write> flow: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> stats: array<vec4<f32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= ${full.nx}u) { return; }
  let id = gid.x + ${full.nx}u * (gid.y + ${full.ny}u * gid.z);
  if (sdf[id] <= 0.0) { flow[id] = vec4<f32>(0.0); stats[id] = vec4<f32>(0.0); return; }
  let mean = flow[id] / views.x;
  let s = stats[id] / views.x;
  let spread = max(s.xy - vec2<f32>(dot(mean.xyz, mean.xyz), mean.w * mean.w), vec2<f32>(0.0));
  flow[id] = mean;
  stats[id] = vec4<f32>(s.zw, sqrt(spread));
}`;
