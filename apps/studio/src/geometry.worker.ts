import {
  bakeField,
  type FittedMesh,
  fitMesh,
  GALLERY,
  type Mesh,
  parseMesh,
} from "@tunnel/geometry";

export type GeometryRequest =
  | { id: number; kind: "gallery"; shape: string }
  | { id: number; kind: "file"; data: ArrayBuffer }
  | { id: number; kind: "turn"; mesh: Mesh; axis: "x" | "z" };

export type GeometryReply = { id: number; fitted: FittedMesh } | { id: number; error: string };

/** A quarter turn that keeps faces the right way round. */
function turn({ positions, indices }: Mesh, axis: "x" | "z"): Mesh {
  const out = new Float32Array(positions.length);
  for (let i = 0; i < out.length; i += 3) {
    const [x, y, z] = positions.subarray(i, i + 3);
    out.set(axis === "x" ? [x, -z, y] : [-y, x, z], i);
  }
  return { positions: out, indices };
}

function load(request: GeometryRequest): Mesh {
  if (request.kind === "file") return parseMesh(request.data);
  if (request.kind === "turn") return turn(request.mesh, request.axis);
  const item = GALLERY.find((g) => g.id === request.shape);
  if (!item) throw new Error(`There is no shape called ${request.shape}`);
  return bakeField(item.sdf);
}

self.onmessage = ({ data }: MessageEvent<GeometryRequest>) => {
  let reply: GeometryReply;
  try {
    reply = { id: data.id, fitted: fitMesh(load(data)) };
  } catch (error) {
    reply = { id: data.id, error: error instanceof Error ? error.message : String(error) };
  }
  self.postMessage(reply);
};
