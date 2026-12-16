import { DIRECTIONS, MIRROR_Y, MIRROR_Z, OPPOSITE, WEIGHTS } from "./lattice.ts";
import type { Grid } from "./tunnel.ts";

const Q = DIRECTIONS.length;
const range = (n: number): number[] => Array.from({ length: n }, (_, i) => i);
const f32 = (v: number): string => (Number.isInteger(v) ? `${v}.0` : `${v}`);
const join = (f: (i: number) => string, sep = "\n  "): string => range(Q).map(f).join(sep);

/** Sum of `terms[i] * name[i]` with zero terms removed and unit terms simplified. */
const combine = (axis: 0 | 1 | 2, name: string): string =>
  range(Q)
    .filter((i) => DIRECTIONS[i][axis] !== 0)
    .map((i) => `${DIRECTIONS[i][axis] > 0 ? "+" : "-"} ${name}${i}`)
    .join(" ")
    .replace(/^\+ /, "");

/** Second moment of the distributions over axes `a` and `b`. */
const second = (a: 0 | 1 | 2, b: 0 | 1 | 2): string =>
  range(Q)
    .filter((i) => DIRECTIONS[i][a] * DIRECTIONS[i][b] !== 0)
    .map((i) => `${DIRECTIONS[i][a] * DIRECTIONS[i][b] > 0 ? "+" : "-"} f${i}`)
    .join(" ")
    .replace(/^\+ /, "");

const constants = (g: Grid): string => /* wgsl */ `
const NX = ${g.nx}u;
const NY = ${g.ny}u;
const NZ = ${g.nz}u;
const N = ${g.nx * g.ny * g.nz}u;
const DIM = vec3<i32>(${g.nx}, ${g.ny}, ${g.nz});

// A cell's mask holds one bit per direction whose *upstream* neighbour is solid, plus these flags.
const SOLID = 1u << 31u;
const INLET = 1u << 30u;
const OUTLET = 1u << 29u;
const WALL = 1u << 28u;
const LINKS = 0x7ffffu;

struct Params {
  omega: f32,   // relaxation rate, sets the viscosity
  inlet: f32,   // inlet speed in lattice units
  weight: f32,  // blending weight when accumulating samples
  slot: u32,    // force history slot
};

const C = array<vec3<i32>, ${Q}>(${join((i) => `vec3<i32>(${DIRECTIONS[i].join(",")})`, ", ")});
const W = array<f32, ${Q}>(${join((i) => f32(WEIGHTS[i]), ", ")});
const OPP = array<u32, ${Q}>(${join((i) => `${OPPOSITE[i]}u`, ", ")});

fn index(p: vec3<i32>) -> u32 {
  return u32(p.x) + NX * (u32(p.y) + NY * u32(p.z));
}
fn position(id: u32) -> vec3<i32> {
  return vec3<i32>(i32(id % NX), i32((id / NX) % NY), i32(id / (NX * NY)));
}

// Distributions are stored as deviations from the rest state, which keeps f32 round-off far below
// the pressure signal. rho here is therefore the density *fluctuation*.
fn equilibrium(i: u32, rho: f32, u: vec3<f32>) -> f32 {
  let cu = dot(vec3<f32>(C[i]), u);
  return W[i] * (rho + (1.0 + rho) * (3.0 * cu + 4.5 * cu * cu - 1.5 * dot(u, u)));
}
`;

/** Marks solids, tunnel walls and the links that cross the body surface. */
export const classifyShader = (g: Grid): string => /* wgsl */ `
${constants(g)}
@group(0) @binding(0) var<storage, read> sdf: array<f32>;
@group(0) @binding(1) var<storage, read_write> mask: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let id = gid.x + NX * (gid.y + NY * gid.z);
  if (gid.x >= NX) { return; }
  if (sdf[id] <= 0.0) { mask[id] = SOLID; return; }
  let p = vec3<i32>(gid);
  var m = 0u;
  if (p.x == 0) { m |= INLET; }
  if (p.x == DIM.x - 1) { m |= OUTLET; }
  if (p.y == 0 || p.y == DIM.y - 1 || p.z == 0 || p.z == DIM.z - 1) { m |= WALL; }
  for (var i = 1u; i < ${Q}u; i++) {
    let q = p - C[i];
    if (all(q >= vec3<i32>(0)) && all(q < DIM) && sdf[index(q)] <= 0.0) { m |= 1u << i; }
  }
  mask[id] = m;
}`;

/**
 * Reflection off the body with linear interpolation (Bouzidi et al.). The wall position along each
 * link comes from the signed distance field, so drag responds smoothly when a shape is rotated by a
 * fraction of a cell instead of jumping as cells switch between solid and fluid.
 */
const bounce = (src: string): string => /* wgsl */ `
fn bounced(i: u32, id: u32, p: vec3<i32>) -> f32 {
  let o = OPP[i];
  let near = sdf[id];
  let far = sdf[index(p - C[i])];
  let q = clamp(near / (near - far), 0.02, 1.0);
  let outgoing = ${src}[o * N + id];
  if (q >= 0.5) {
    return outgoing / (2.0 * q) + (1.0 - 1.0 / (2.0 * q)) * ${src}[i * N + id];
  }
  let behind = p + C[i];
  if (any(behind < vec3<i32>(0)) || any(behind >= DIM)) { return outgoing; }
  let b = index(behind);
  if (sdf[b] <= 0.0) { return outgoing; }
  return 2.0 * q * outgoing + (1.0 - 2.0 * q) * ${src}[o * N + b];
}`;

/**
 * One time step: pull-stream, apply boundaries, then a regularized collision (Latt & Chopard). The
 * non-equilibrium part is rebuilt from the viscous stress alone, which discards the lattice's
 * unphysical ghost modes. A plain two-relaxation-time collision was tried first: equally accurate,
 * but it blew up for blunt bodies above Re 180 at this resolution.
 */
export const stepShader = (g: Grid): string => {
  const offset = (i: number): number => {
    const [x, y, z] = DIRECTIONS[i];
    return x + g.nx * (y + g.ny * z);
  };
  const upstream = (i: number): string => {
    const o = offset(i);
    return o === 0 ? "id" : o > 0 ? `id - ${o}u` : `id + ${-o}u`;
  };
  const pairs = range((Q - 1) / 2).map((k) => 2 * k + 1);
  return /* wgsl */ `
${constants(g)}
const MY = array<u32, ${Q}>(${join((i) => `${MIRROR_Y[i]}u`, ", ")});
const MZ = array<u32, ${Q}>(${join((i) => `${MIRROR_Z[i]}u`, ", ")});

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@group(0) @binding(3) var<storage, read> mask: array<u32>;
@group(0) @binding(4) var<storage, read> sdf: array<f32>;
${bounce("src")}

fn pull(i: u32, id: u32, p: vec3<i32>, m: u32) -> f32 {
  if ((m & (1u << i)) != 0u) { return bounced(i, id, p); }
  // Frictionless side walls: a particle arriving from outside is the mirror image of one inside.
  var q = p - C[i];
  var d = i;
  if (q.y < 0 || q.y >= DIM.y) { q.y = p.y; d = MY[d]; }
  if (q.z < 0 || q.z >= DIM.z) { q.z = p.z; d = MZ[d]; }
  return src[d * N + index(q)];
}

struct Moments { rho: f32, u: vec3<f32> };

fn momentsAt(id: u32) -> Moments {
  var rho = 0.0;
  var mom = vec3<f32>(0.0);
  for (var i = 0u; i < ${Q}u; i++) {
    let f = src[i * N + id];
    rho += f;
    mom += vec3<f32>(C[i]) * f;
  }
  return Moments(rho, mom / (1.0 + rho));
}

// Characteristic open boundaries: sound leaves through both ends instead of ringing along the
// tunnel, while the wave entering from outside slowly steers the inlet towards its set speed and the
// outlet towards zero pressure. Of the neighbour's non-equilibrium only the viscous stress is
// carried over; copying it whole would recycle undamped ghost modes and destabilise thin flows.
const SOUND = 0.57735027;
const STEER_SPEED = 4.0 * SOUND / f32(NX);
const STEER_PRESSURE = 0.3 * SOUND / f32(NX);

fn openBoundary(id: u32, inlet: bool) {
  let nb = select(id - 1u, id + 1u, inlet);
  let near = momentsAt(nb);
  let own = momentsAt(id);
  let cc = SOUND * SOUND;
  // Wave amplitudes: pressure plus (downstream) or minus (upstream) impedance times velocity.
  let side = select(1.0, -1.0, inlet);
  let speed = SOUND + side * P.inlet;
  let leaving = speed * (cc * (near.rho - own.rho) + side * SOUND * (near.u.x - own.u.x));
  let entering = select(
    -STEER_PRESSURE * cc * own.rho,
    STEER_SPEED * SOUND * (P.inlet - own.u.x),
    inlet);
  let rho = own.rho + 0.5 * (leaving + entering) / cc;
  let ux = own.u.x + 0.5 * side * (leaving - entering) / SOUND;
  let u = vec3<f32>(ux, select(near.u.yz, vec2<f32>(0.0), inlet));
  var diagonal = vec3<f32>(0.0);
  var shear = vec3<f32>(0.0);  // xy, xz, yz
  for (var i = 1u; i < ${Q}u; i++) {
    let c = vec3<f32>(C[i]);
    let f = src[i * N + nb] - equilibrium(i, near.rho, near.u);
    diagonal += c * c * f;
    shear += c.xxy * c.yzz * f;
  }
  for (var i = 0u; i < ${Q}u; i++) {
    let c = vec3<f32>(C[i]);
    let stress = dot(c * c - 1.0 / 3.0, diagonal) + 2.0 * dot(c.xxy * c.yzz, shear);
    dst[i * N + id] = equilibrium(i, rho, u) + 4.5 * W[i] * stress;
  }
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= NX) { return; }
  let id = gid.x + NX * (gid.y + NY * gid.z);
  let m = mask[id];
  if ((m & SOLID) != 0u) { return; }
  if ((m & (INLET | OUTLET)) != 0u) { openBoundary(id, (m & INLET) != 0u); return; }

  ${join((i) => `var f${i}: f32;`)}
  if (m == 0u) {
  ${join((i) => `f${i} = src[${i}u * N + ${upstream(i)}];`)}
  } else {
  let p = vec3<i32>(gid);
  f0 = src[id];
  ${range(Q)
    .slice(1)
    .map((i) => `f${i} = pull(${i}u, id, p, m);`)
    .join("\n  ")}
  }

  let rho = ${join((i) => `f${i}`, " + ")};
  let inv = 1.0 / (1.0 + rho);
  let ux = (${combine(0, "f")}) * inv;
  let uy = (${combine(1, "f")}) * inv;
  let uz = (${combine(2, "f")}) * inv;
  let xx = ux * ux; let yy = uy * uy; let zz = uz * uz;
  let usq = 1.5 * (xx + yy + zz);
  let m1 = 1.0 + rho;

  // Non-equilibrium momentum flux: what is left after removing pressure and advection.
  let keep = 1.0 - P.omega;
  let sxx = keep * (${second(0, 0)} - rho / 3.0 - m1 * xx);
  let syy = keep * (${second(1, 1)} - rho / 3.0 - m1 * yy);
  let szz = keep * (${second(2, 2)} - rho / 3.0 - m1 * zz);
  let sxy = keep * (${second(0, 1)} - m1 * ux * uy);
  let sxz = keep * (${second(0, 2)} - m1 * ux * uz);
  let syz = keep * (${second(1, 2)} - m1 * uy * uz);
  let trace = (sxx + syy + szz) / 3.0;

  dst[id] = ${f32(WEIGHTS[0])} * (rho - m1 * usq - 4.5 * trace);
  ${pairs
    .map((i) => {
      const d = DIRECTIONS[i];
      const axes = ([0, 1, 2] as const).filter((a) => d[a] !== 0);
      const name = ["x", "y", "z"];
      const sum = (terms: [number, string][]): string =>
        terms
          .map(([c, n]) => `${c > 0 ? "+" : "-"} ${n}`)
          .join(" ")
          .replace(/^\+ /, "");
      const stress = axes.flatMap((a, k) => [
        [1, `s${name[a]}${name[a]}`] as [number, string],
        ...axes
          .slice(k + 1)
          .map((b): [number, string] => [d[a] * d[b], `2.0 * s${name[a]}${name[b]}`]),
      ]);
      return `{
    let cu = ${sum(axes.map((a) => [d[a], `u${name[a]}`]))};
    let even = rho + m1 * (4.5 * cu * cu - usq) + 4.5 * (${sum(stress)} - trace);
    let odd = 3.0 * m1 * cu;
    dst[${i}u * N + id] = ${f32(WEIGHTS[i])} * (even + odd);
    dst[${i + 1}u * N + id] = ${f32(WEIGHTS[i])} * (even - odd);
  }`;
    })
    .join("\n  ")}
}`;
};

/**
 * Starts the solver from a macroscopic field (velocity over inlet speed, pressure coefficient).
 * The non-equilibrium part is rebuilt from velocity gradients (Chapman-Enskog); starting from pure
 * equilibrium would throw the viscous stress away and cause a start-up shock.
 */
export const seedShader = (g: Grid): string => /* wgsl */ `
${constants(g)}
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> field: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> mask: array<u32>;
@group(0) @binding(3) var<storage, read_write> dst: array<f32>;

// One-sided differences next to walls: solid cells are treated as missing, not as zero velocity.
fn slope(id: u32, p: vec3<i32>, axis: u32) -> vec3<f32> {
  var e = vec3<i32>(0);
  e[axis] = 1;
  let here = field[id].xyz;
  var lo = here; var hi = here; var h = 0.0;
  if (p[axis] > 0) { let j = index(p - e); if ((mask[j] & SOLID) == 0u) { lo = field[j].xyz; h += 1.0; } }
  if (p[axis] < DIM[axis] - 1) { let j = index(p + e); if ((mask[j] & SOLID) == 0u) { hi = field[j].xyz; h += 1.0; } }
  return select(vec3<f32>(0.0), (hi - lo) / h, h > 0.0) * P.inlet;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= NX) { return; }
  let id = gid.x + NX * (gid.y + NY * gid.z);
  if ((mask[id] & SOLID) != 0u) {
    for (var i = 0u; i < ${Q}u; i++) { dst[i * N + id] = 0.0; }
    return;
  }
  let p = vec3<i32>(gid);
  let u = field[id].xyz * P.inlet;
  let rho = 1.5 * P.inlet * P.inlet * field[id].w;
  let gx = slope(id, p, 0u);
  let gy = slope(id, p, 1u);
  let gz = slope(id, p, 2u);
  let trace = gx.x + gy.y + gz.z;
  let scale = -3.0 * (1.0 + rho) * (1.0 / P.omega - 1.0);
  for (var i = 0u; i < ${Q}u; i++) {
    let c = vec3<f32>(C[i]);
    let strain = c.x * dot(c, gx) + c.y * dot(c, gy) + c.z * dot(c, gz) - trace / 3.0;
    dst[i * N + id] = equilibrium(i, rho, u) + W[i] * scale * strain;
  }
}`;

/** Blends the current velocity and pressure into a running mean: mean += weight * (now - mean). */
export const sampleShader = (g: Grid): string => /* wgsl */ `
${constants(g)}
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read> mask: array<u32>;
@group(0) @binding(3) var<storage, read_write> mean: array<vec4<f32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= NX) { return; }
  let id = gid.x + NX * (gid.y + NY * gid.z);
  if ((mask[id] & SOLID) != 0u) { mean[id] = vec4<f32>(0.0); return; }
  ${join((i) => `let f${i} = src[${i}u * N + id];`)}
  let rho = ${join((i) => `f${i}`, " + ")};
  let mom = vec3<f32>(${([0, 1, 2] as const).map((a) => combine(a, "f")).join(",\n    ")});
  let now = vec4<f32>(mom / ((1.0 + rho) * P.inlet), rho / (1.5 * P.inlet * P.inlet));
  // The first sample replaces the mean outright, so nothing survives from a previous run.
  if (P.weight >= 1.0) { mean[id] = now; } else { mean[id] += P.weight * (now - mean[id]); }
}`;

/** Fixed-point scale for summing forces with integer atomics; resolves 1e-8 lattice units. */
export const FORCE_SCALE = 1e8;

/** Momentum handed to the body across every cut link, summed into one slot of the history. */
export const forceShader = (g: Grid): string => /* wgsl */ `
${constants(g)}
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read> mask: array<u32>;
@group(0) @binding(3) var<storage, read> sdf: array<f32>;
@group(0) @binding(4) var<storage, read_write> history: array<atomic<i32>>;
${bounce("src")}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= NX) { return; }
  let id = gid.x + NX * (gid.y + NY * gid.z);
  let m = mask[id];
  if ((m & SOLID) != 0u || (m & LINKS) == 0u) { return; }
  let p = vec3<i32>(gid);
  var force = vec3<f32>(0.0);
  for (var i = 1u; i < ${Q}u; i++) {
    if ((m & (1u << i)) == 0u) { continue; }
    force -= vec3<f32>(C[i]) * (src[OPP[i] * N + id] + bounced(i, id, p));
  }
  let fixed = vec3<i32>(round(force * ${f32(FORCE_SCALE)}));
  atomicAdd(&history[P.slot * 4u], fixed.x);
  atomicAdd(&history[P.slot * 4u + 1u], fixed.y);
  atomicAdd(&history[P.slot * 4u + 2u], fixed.z);
}`;
