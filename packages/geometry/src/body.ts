import type { Gpu } from "@tunnel/gpu";
import { bakeMesh } from "./bake-mesh.ts";
import { type Mesh, meshBounds, simplify } from "./mesh.ts";
import type { Sdf } from "./shapes.ts";
import { surfaceNets } from "./surface-nets.ts";

/** Samples per side of a body's own distance field. */
export const BODY_RES = 64;
/** The body fills this fraction of its [-1,1]³ box, leaving a margin for the field around it. */
const FILL = 0.86;
const MAX_TRIANGLES = 8192;

/**
 * A shape in its canonical form: an exact distance field on a small grid in body axes.
 *
 * Training shapes and uploads go through the same conversion, so the model never meets a
 * differently prepared input in production.
 */
export interface Body {
  /** BODY_RES³ signed distances in body units. */
  sdf: Float32Array;
  /** Surface used for drawing, in body units. */
  mesh: Mesh;
  /** Radius of the bounding sphere around the body centre. */
  radius: number;
  /** Diameter of a disc whose area equals the body's average silhouette (surface / 4, Cauchy). */
  silhouette: number;
  volume: number;
  /** True when the upload had no interior and was thickened into a thin shell. */
  shell: boolean;
}

const coordinate = (i: number): number => ((i + 0.5) * 2) / BODY_RES - 1;

function measure(sdf: Float32Array): { volume: number; surface: number } {
  const h = 2 / BODY_RES;
  let volume = 0;
  let surface = 0;
  for (const d of sdf) {
    volume += Math.min(1, Math.max(0, 0.5 - d / h));
    const t = Math.abs(d) / (1.5 * h);
    if (t < 1) surface += (1 + Math.cos(Math.PI * t)) / (3 * h);
  }
  return { volume: volume * h ** 3, surface: surface * h ** 3 };
}

/** A mesh centred and scaled into the body box, plus a light version for computing distances. */
export interface FittedMesh {
  full: Mesh;
  light: Mesh;
}

/** CPU half of the conversion. Can run in a worker: it only touches plain arrays. */
export function fitMesh(input: Mesh): FittedMesh {
  const { min, max } = meshBounds(input);
  const center = min.map((v, a) => (v + max[a]) / 2);
  const scale = FILL / Math.max(...max.map((v, a) => v - center[a]));
  const full: Mesh = {
    positions: input.positions.map((v, i) => (v - center[i % 3]) * scale),
    indices: input.indices,
  };
  return { full, light: simplify(full, MAX_TRIANGLES) };
}

/** GPU half: computes the exact distance field and the size measures used for placement. */
export async function bakeBody(gpu: Gpu, { full, light }: FittedMesh): Promise<Body> {
  let sdf = await bakeMesh(gpu, light, BODY_RES);
  let { volume, surface } = measure(sdf);
  let mesh = full;
  // No sample lies deeper than half a spacing: the surface encloses nothing.
  const shell = sdf.every((d) => d > -1 / BODY_RES);
  if (shell) {
    const thickness = 2.2 / BODY_RES;
    sdf = sdf.map((d) => Math.abs(d) - thickness);
    ({ volume, surface } = measure(sdf));
    mesh = meshOf(sdf);
  }
  let radius = 0;
  for (let i = 0; i < mesh.positions.length; i += 3) {
    const [x, y, z] = mesh.positions.subarray(i, i + 3);
    radius = Math.max(radius, Math.hypot(x, y, z));
  }
  return { sdf, mesh, radius, silhouette: Math.sqrt(surface / Math.PI), volume, shell };
}

const meshOf = (sdf: Float32Array): Mesh => {
  const raw = surfaceNets(sdf, BODY_RES);
  return { positions: raw.positions.map(coordinate), indices: raw.indices };
};

/** Samples an implicit shape and extracts its surface, scaled to fill the box. */
export function bakeField(shape: Sdf): Mesh {
  const sample = (center: number[], half: number): Float32Array => {
    const out = new Float32Array(BODY_RES ** 3);
    const at = (i: number, a: number): number => center[a] + coordinate(i) * half;
    let k = 0;
    for (let z = 0; z < BODY_RES; z++)
      for (let y = 0; y < BODY_RES; y++)
        for (let x = 0; x < BODY_RES; x++) out[k++] = shape(at(x, 0), at(y, 1), at(z, 2));
    return out;
  };
  // A first pass over a generous box finds the extent; the second spends all samples on the body.
  const coarse = meshOf(sample([0, 0, 0], 2));
  if (coarse.positions.length === 0) throw new Error("The shape is empty");
  const { min, max } = meshBounds(coarse);
  const center = min.map((v, a) => v + max[a]);
  const half = Math.max(...max.map((v, a) => v - min[a])) / FILL;
  return meshOf(sample(center, half));
}

/** Converts any triangle mesh. Units and position do not matter; proportions are preserved. */
export const bodyFromMesh = (gpu: Gpu, mesh: Mesh): Promise<Body> => bakeBody(gpu, fitMesh(mesh));

export const bodyFromSdf = (gpu: Gpu, shape: Sdf): Promise<Body> =>
  bodyFromMesh(gpu, bakeField(shape));

export interface Placement {
  /** Lattice cells per body unit. */
  scale: number;
  /** Overall length (bounding-sphere diameter) in cells; the Reynolds number is based on it. */
  length: number;
}

/** Longest body and largest average silhouette that keep blockage and wall distance acceptable. */
const MAX_LENGTH = 48;
const MAX_SILHOUETTE = 18;

/** Chooses the size of the model in the tunnel. Independent of attitude, like a real model. */
export function placementOf(body: Body): Placement {
  const scale = Math.min(MAX_LENGTH / (2 * body.radius), MAX_SILHOUETTE / body.silhouette);
  return { scale, length: 2 * body.radius * scale };
}
