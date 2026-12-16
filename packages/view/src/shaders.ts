export interface Dims {
  nx: number;
  ny: number;
  nz: number;
}

export const THREADS = { rows: 11, columns: 18, strands: 5, points: 190 } as const;
export const THREAD_COUNT = THREADS.rows * THREADS.columns * THREADS.strands;
export const FRAME_BYTES = 176;

const shared = (g: Dims): string => /* wgsl */ `
const DIM = vec3<i32>(${g.nx}, ${g.ny}, ${g.nz});
struct Frame {
  matrix: mat4x4<f32>,
  eye: vec4<f32>,
  size: vec4<f32>,       // canvas width, height, pixel ratio, seconds
  body: vec4<f32>,       // centre, radius in cells
  // fray scale, pressure on body (0/1), slice field (0 none, 1 speed, 2 pressure, 3 doubt), doubt scale
  show: vec4<f32>,
  blend: vec4<f32>,      // how far the displayed field moves towards the newest one this frame
  pad: vec4<f32>,
};
@group(0) @binding(0) var<uniform> F: Frame;

fn cell(p: vec3<i32>) -> u32 {
  let q = clamp(p, vec3<i32>(0), DIM - 1);
  return u32(q.x + DIM.x * (q.y + DIM.y * q.z));
}`;

/** Trilinear lookup in a cell-centred storage buffer. */
const lookup = (name: string, buffer: string, type: string): string => /* wgsl */ `
fn ${name}(p: vec3<f32>) -> ${type} {
  let g = p - 0.5;
  let i = vec3<i32>(floor(g));
  let t = g - floor(g);
  let e = vec2<i32>(0, 1);
  let a = mix(${buffer}[cell(i)], ${buffer}[cell(i + e.yxx)], t.x);
  let b = mix(${buffer}[cell(i + e.xyx)], ${buffer}[cell(i + e.yyx)], t.x);
  let c = mix(${buffer}[cell(i + e.xxy)], ${buffer}[cell(i + e.yxy)], t.x);
  let d = mix(${buffer}[cell(i + e.xyy)], ${buffer}[cell(i + e.yyy)], t.x);
  return mix(mix(a, b, t.y), mix(c, d, t.y), t.z);
}`;

const colors = /* wgsl */ `
// Air moving at the undisturbed speed recedes into grey; only what the body does to it has colour.
fn speedColor(speed: f32) -> vec3<f32> {
  let slow = vec3<f32>(0.42, 0.03, 0.22);
  let calm = vec3<f32>(0.20, 0.27, 0.30);
  let fast = vec3<f32>(0.01, 0.16, 0.72);
  if (speed < 1.0) { return mix(slow, calm, smoothstep(0.25, 0.97, speed)); }
  return mix(calm, fast, smoothstep(1.02, 1.28, speed));
}
fn pressureColor(cp: f32) -> vec3<f32> {
  let suction = vec3<f32>(0.03, 0.17, 0.58);
  let neutral = vec3<f32>(0.80, 0.80, 0.76);
  let push = vec3<f32>(0.62, 0.05, 0.06);
  let t = clamp(cp, -1.2, 1.2);
  return select(mix(neutral, suction, sqrt(-t / 1.2)), mix(neutral, push, sqrt(t / 1.2)), t > 0.0);
}
const AMBER = vec3<f32>(0.80, 0.33, 0.0);
`;

/** Eases the displayed field towards the newest result, so corrections are seen, not just swapped. */
export const easeShader = (g: Dims): string => /* wgsl */ `
${shared(g)}
@group(0) @binding(1) var<storage, read> flow: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> doubt: array<f32>;
@group(0) @binding(3) var<storage, read_write> shownFlow: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> shownDoubt: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= u32(DIM.x)) { return; }
  let id = gid.x + u32(DIM.x) * (gid.y + u32(DIM.y) * gid.z);
  shownFlow[id] = mix(shownFlow[id], flow[id], F.blend.x);
  shownDoubt[id] = mix(shownDoubt[id], doubt[id], F.blend.x);
}`;

/**
 * Traces threads of air through the displayed field. Each thread is a bundle of strands. Doubt
 * gathered along the way pushes the strands apart, so a thread frays exactly where, and as much as,
 * the prediction is unsure.
 */
export const traceShader = (g: Dims): string => /* wgsl */ `
${shared(g)}
@group(0) @binding(1) var<storage, read> flow: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> doubt: array<f32>;
@group(0) @binding(3) var<storage, read> sdf: array<f32>;
@group(0) @binding(4) var<storage, read_write> points: array<vec4<f32>>;  // position, speed
@group(0) @binding(5) var<storage, read_write> frayed: array<f32>;
${lookup("flowAt", "flow", "vec4<f32>")}
${lookup("doubtAt", "doubt", "f32")}
${lookup("distanceAt", "sdf", "f32")}

fn hash(n: u32) -> f32 {
  var x = n * 747796405u + 2891336453u;
  x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
  return f32((x >> 22u) ^ x) / 4294967295.0;
}

@compute @workgroup_size(8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= ${THREAD_COUNT}u) { return; }
  let bundle = gid.x / ${THREADS.strands}u;
  let strand = gid.x % ${THREADS.strands}u;
  let column = bundle % ${THREADS.columns}u;
  let row = bundle / ${THREADS.columns}u;
  let spread = max(F.body.w * 1.35, 11.0);
  // Threads are released from a rake just ahead of the body, denser near its axis.
  let a = (f32(column) + 0.5 + 0.5 * f32(row & 1u)) / ${THREADS.columns}.0 * 2.0 - 1.0;
  let b = (f32(row) + 0.5) / ${THREADS.rows}.0 * 2.0 - 1.0;
  let warp = vec2<f32>(a, b) * (0.55 + 0.45 * abs(vec2<f32>(a, b)));
  var p = vec3<f32>(1.0, F.body.y + warp.x * spread, F.body.z + warp.y * spread * 0.8);
  p = clamp(p, vec3<f32>(1.0), vec3<f32>(DIM) - 1.0);
  let angle = 6.2831853 * (f32(strand) / ${THREADS.strands}.0 + hash(bundle));
  let loose = select(0.45 + 0.75 * hash(gid.x * 3u + 1u), 0.0, strand == 0u);
  var gathered = 0.0;
  var ended = false;
  for (var i = 0u; i < ${THREADS.points}u; i++) {
    let at = gid.x * ${THREADS.points}u + i;
    let f = flowAt(p);
    let speed = length(f.xyz);
    let dir = f.xyz / max(speed, 1e-4);
    let side = normalize(cross(dir, vec3<f32>(0.0, 0.31, 0.95)));
    let up = cross(side, dir);
    let wobble = angle + 0.035 * f32(i) * (hash(gid.x * 7u) - 0.5);
    let offset = (side * cos(wobble) + up * sin(wobble)) * loose * min(gathered, 5.0);
    points[at] = vec4<f32>(p + offset, select(speed, -1.0, ended));
    frayed[at] = min(gathered, 5.0);
    if (ended) { continue; }
    let mid = flowAt(p + dir * 0.35);
    let next = p + normalize(mid.xyz + vec3<f32>(1e-5, 0.0, 0.0)) * 0.7;
    ended = speed < 0.02 || distanceAt(next) < 0.15 || next.x > f32(DIM.x) - 1.0 || next.x < 0.5;
    // Fraying follows local doubt and relaxes slowly once the thread is back in well-known air.
    let local = max(doubtAt(p) * F.show.w - 0.02, 0.0) * F.show.x;
    gathered = mix(gathered, local, select(0.03, 0.2, local > gathered));
    if (!ended) { p = next; }
  }
}`;

export const threadShader = (g: Dims): string => /* wgsl */ `
${shared(g)}
${colors}
@group(0) @binding(1) var<storage, read> points: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> frayed: array<f32>;
struct Out {
  @builtin(position) position: vec4<f32>,
  @location(0) color: vec3<f32>,
  @location(1) alpha: f32,
  @location(2) across: f32,
};

@vertex
fn vertex(@builtin(vertex_index) v: u32, @builtin(instance_index) thread: u32) -> Out {
  let i = v / 2u;
  let side = f32(v & 1u) * 2.0 - 1.0;
  let base = thread * ${THREADS.points}u;
  let here = points[base + i];
  let before = points[base + max(i, 1u) - 1u];
  let after = points[base + min(i + 1u, ${THREADS.points - 1}u)];
  let c = F.matrix * vec4<f32>(here.xyz, 1.0);
  let p = F.matrix * vec4<f32>(before.xyz, 1.0);
  let n = F.matrix * vec4<f32>(after.xyz, 1.0);
  let way = (n.xy / n.w - p.xy / p.w) * F.size.xy;
  let len = length(way);
  let normal = select(vec2<f32>(0.0), vec2<f32>(-way.y, way.x) / len, len > 1e-4);
  let strand = thread % ${THREADS.strands}u;
  let loose = frayed[base + i];
  let opened = smoothstep(0.08, 0.5, loose);

  // Slow brightness waves travel with the air, so direction and speed are visible at a glance.
  let bundle = thread / ${THREADS.strands}u;
  let wave = 0.5 + 0.5 * sin(f32(i) * 0.16 - F.size.w * 3.2 + f32(bundle) * 2.4);
  let width = select(0.5, 0.85, strand == 0u) * F.size.z * (1.0 + 0.5 * wave) * clamp(190.0 / c.w, 0.6, 1.6);

  var out: Out;
  out.position = vec4<f32>(c.xy + normal * side * (width + F.size.z * 0.5) / F.size.xy * 2.0 * c.w, c.zw);
  out.color = mix(speedColor(max(here.w, 0.0)), AMBER, 0.85 * smoothstep(0.1, 0.9, loose));
  let ends = smoothstep(0.0, 12.0, f32(i));
  // Undisturbed air stays faint, and threads between the viewer and the model step aside.
  let event = mix(0.34, 1.0, max(smoothstep(0.03, 0.22, abs(here.w - 1.0)), opened));
  let sight = here.xyz - F.eye.xyz;
  let reach = dot(F.body.xyz - F.eye.xyz, normalize(sight));
  let miss = length(F.body.xyz - F.eye.xyz - normalize(sight) * reach) / F.body.w;
  let blocks = (1.0 - smoothstep(0.55, 0.95, miss)) * smoothstep(0.0, 0.5 * F.body.w, reach - length(sight));
  let strength = select(0.75 * opened, 1.0 - 0.35 * opened, strand == 0u);
  out.alpha = select(strength * ends * event * (1.0 - 0.88 * blocks) * (0.5 + 0.5 * wave), 0.0, here.w < 0.0);
  out.across = side * (width + F.size.z * 0.5) / width;
  return out;
}

@fragment
fn fragment(in: Out) -> @location(0) vec4<f32> {
  let edge = 1.0 - smoothstep(0.55, 1.25, abs(in.across));
  let a = in.alpha * edge;
  return vec4<f32>(in.color * a, a);
}`;

export const bodyShader = (g: Dims): string => /* wgsl */ `
${shared(g)}
${colors}
struct Pose { r0: vec4<f32>, r1: vec4<f32>, r2: vec4<f32> };  // rows of body->tunnel; r0.w = scale
@group(0) @binding(1) var<storage, read> flow: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> sdf: array<f32>;
@group(0) @binding(3) var<uniform> pose: Pose;
struct Out {
  @builtin(position) position: vec4<f32>,
  @location(0) world: vec3<f32>,
  @location(1) normal: vec3<f32>,
};

@vertex
fn vertex(@location(0) position: vec3<f32>, @location(1) normal: vec3<f32>) -> Out {
  let turn = transpose(mat3x3<f32>(pose.r0.xyz, pose.r1.xyz, pose.r2.xyz));
  var out: Out;
  out.world = turn * position * pose.r0.w + F.body.xyz;
  out.normal = turn * normal;
  out.position = F.matrix * vec4<f32>(out.world, 1.0);
  return out;
}

// Pressure just outside the surface: an average over the fluid cells around the point.
fn surfacePressure(p: vec3<f32>) -> f32 {
  let i = vec3<i32>(floor(p - 0.5));
  let t = p - 0.5 - floor(p - 0.5);
  var sum = 0.0;
  var weight = 1e-6;
  for (var k = 0; k < 8; k++) {
    let o = vec3<i32>(k & 1, (k >> 1) & 1, k >> 2);
    let id = cell(i + o);
    if (sdf[id] <= 0.0) { continue; }
    let w3 = mix(1.0 - t, t, vec3<f32>(o));
    let w = w3.x * w3.y * w3.z + 1e-4;
    sum += w * flow[id].w;
    weight += w;
  }
  return sum / weight;
}

@fragment
fn fragment(in: Out, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
  let n = normalize(in.normal) * select(-1.0, 1.0, front);
  let view = normalize(F.eye.xyz - in.world);
  let key = normalize(vec3<f32>(-0.45, -0.55, 0.9));
  let light = 0.30 + 0.62 * max(dot(n, key), 0.0) + 0.20 * (0.5 + 0.5 * n.z);
  let rim = pow(1.0 - max(dot(n, view), 0.0), 3.0) * 0.16;
  let paint = mix(vec3<f32>(0.10, 0.13, 0.15), pressureColor(surfacePressure(in.world + n * 0.9)), F.show.y);
  return vec4<f32>(paint * light * 1.12 + rim, 1.0);
}`;

export const roomShader = (g: Dims): string => /* wgsl */ `
${shared(g)}
struct Out { @builtin(position) position: vec4<f32>, @location(0) alpha: f32 };
// The twelve edges of the test section, plus ticks along the floor every eight cells.
@vertex
fn vertex(@builtin(vertex_index) v: u32) -> Out {
  let d = vec3<f32>(DIM);
  var p = vec3<f32>(0.0);
  var alpha = 0.3;
  if (v < 24u) {
    let axis = v / 8u;
    let k = (v / 2u) % 4u;
    let end = f32(v & 1u);
    let a = f32(k & 1u);
    let b = f32(k >> 1u);
    if (axis == 0u) { p = vec3<f32>(end, a, b); }
    if (axis == 1u) { p = vec3<f32>(a, end, b); }
    if (axis == 2u) { p = vec3<f32>(a, b, end); }
    p *= d;
  } else {
    let t = (v - 24u) / 2u;
    p = vec3<f32>(f32(t + 1u) * 8.0, f32(v & 1u) * select(2.0, 4.0, (t + 1u) % 4u == 0u), 0.0);
  }
  var out: Out;
  out.position = F.matrix * vec4<f32>(p, 1.0);
  out.alpha = alpha;
  return out;
}
@fragment
fn fragment(in: Out) -> @location(0) vec4<f32> {
  return vec4<f32>(vec3<f32>(0.08, 0.14, 0.17) * in.alpha, in.alpha);
}`;

export const sliceShader = (g: Dims): string => /* wgsl */ `
${shared(g)}
${colors}
@group(0) @binding(1) var<storage, read> flow: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> doubt: array<f32>;
@group(0) @binding(3) var<storage, read> sdf: array<f32>;
${lookup("flowAt", "flow", "vec4<f32>")}
${lookup("doubtAt", "doubt", "f32")}
${lookup("distanceAt", "sdf", "f32")}
struct Out { @builtin(position) position: vec4<f32>, @location(0) world: vec3<f32> };
@vertex
fn vertex(@builtin(vertex_index) v: u32) -> Out {
  let c = vec2<f32>(f32(v & 1u), f32(v >> 1u));
  var out: Out;
  out.world = vec3<f32>(c.x * f32(DIM.x), F.body.y, c.y * f32(DIM.z));
  out.position = F.matrix * vec4<f32>(out.world, 1.0);
  return out;
}
@fragment
fn fragment(in: Out) -> @location(0) vec4<f32> {
  if (distanceAt(in.world) < 0.0) { discard; }
  let f = flowAt(in.world);
  var color: vec3<f32>;
  var a: f32;
  if (F.show.z < 1.5) {
    let s = length(f.xyz);
    color = speedColor(s);
    a = clamp((abs(s - 1.0) - 0.05) * 2.4, 0.0, 0.85);
  } else if (F.show.z < 2.5) {
    color = pressureColor(f.w);
    a = clamp(abs(f.w) * 3.0, 0.0, 0.85);
  } else {
    color = AMBER;
    a = clamp(doubtAt(in.world) * F.show.w * 4.0, 0.0, 0.9);
  }
  return vec4<f32>(color * a, a);
}`;
