import { type Mesh, meshBounds, meshFromSoup } from "./mesh.ts";

const MAX_TRIANGLES = 4_000_000;
const UNRECOGNISED = "This isn’t a 3D model the tunnel can read. Use STL, OBJ or GLB";

/** Reads STL (binary or ASCII), OBJ and GLB. The format is detected from content, not the name. */
export function parseMesh(data: ArrayBuffer): Mesh {
  const mesh = validate(detect(data));
  const { min, max } = meshBounds(mesh);
  if (!(Math.max(...max.map((v, a) => v - min[a])) > 0)) throw new Error("The mesh has no size");
  return mesh;
}

function detect(data: ArrayBuffer): Mesh {
  if (data.byteLength < 15) throw new Error(UNRECOGNISED);
  const view = new DataView(data);
  if (view.getUint32(0, true) === 0x46546c67) return parseGlb(view);
  // Some binary STL files start with "solid", so the exact length is the only reliable test.
  if (data.byteLength >= 84 && data.byteLength === 84 + view.getUint32(80, true) * 50) {
    return parseBinaryStl(view);
  }
  const text = new TextDecoder().decode(data);
  if (/^\s*solid\b/.test(text) && /\bvertex\b/.test(text)) return parseAsciiStl(text);
  if (/^\s*v\s+[-\d.]/m.test(text) && /^\s*f\s+\d/m.test(text)) return parseObj(text);
  throw new Error(UNRECOGNISED);
}

function validate(mesh: Mesh): Mesh {
  const count = mesh.indices.length / 3;
  if (count < 4) throw new Error("The model needs at least four triangles");
  if (count > MAX_TRIANGLES) throw new Error("The model has more than four million triangles");
  if (!mesh.positions.every(Number.isFinite)) throw new Error("The model has invalid coordinates");
  const vertices = mesh.positions.length / 3;
  if (mesh.indices.some((i) => i >= vertices)) throw new Error("The model has broken faces");
  return mesh;
}

function parseBinaryStl(view: DataView): Mesh {
  const count = view.getUint32(80, true);
  if (count > MAX_TRIANGLES) throw new Error("The model has more than four million triangles");
  const soup = new Float32Array(count * 9);
  for (let t = 0; t < count; t++) {
    for (let k = 0; k < 9; k++) soup[t * 9 + k] = view.getFloat32(84 + t * 50 + 12 + k * 4, true);
  }
  return meshFromSoup(soup);
}

function parseAsciiStl(text: string): Mesh {
  const soup: number[] = [];
  for (const m of text.matchAll(/\bvertex\s+(\S+)\s+(\S+)\s+(\S+)/g)) {
    soup.push(Number(m[1]), Number(m[2]), Number(m[3]));
  }
  return meshFromSoup(Float32Array.from(soup.slice(0, soup.length - (soup.length % 9))));
}

function parseObj(text: string): Mesh {
  const positions: number[] = [];
  const indices: number[] = [];
  for (const line of text.split("\n")) {
    const parts = line.trim().split(/\s+/);
    if (parts[0] === "v") positions.push(Number(parts[1]), Number(parts[2]), Number(parts[3]));
    if (parts[0] !== "f") continue;
    const count = positions.length / 3;
    const face = parts.slice(1).map((p) => {
      const i = Number.parseInt(p, 10);
      return i < 0 ? count + i : i - 1;
    });
    for (let k = 2; k < face.length; k++) indices.push(face[0], face[k - 1], face[k]);
  }
  return { positions: Float32Array.from(positions), indices: Uint32Array.from(indices) };
}

type Mat4 = readonly number[];
const IDENTITY: Mat4 = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];

/** Column-major product, as glTF stores matrices. */
const multiply = (a: Mat4, b: Mat4): Mat4 =>
  Array.from({ length: 16 }, (_, i) => {
    const row = i % 4;
    const col = i - row;
    return [0, 1, 2, 3].reduce((s, k) => s + a[k * 4 + row] * b[col + k], 0);
  });

interface GltfNode {
  mesh?: number;
  children?: number[];
  matrix?: number[];
  translation?: number[];
  rotation?: number[];
  scale?: number[];
}

function localMatrix(n: GltfNode): Mat4 {
  if (n.matrix) return n.matrix;
  const [x, y, z, w] = n.rotation ?? [0, 0, 0, 1];
  const [sx, sy, sz] = n.scale ?? [1, 1, 1];
  const [tx, ty, tz] = n.translation ?? [0, 0, 0];
  return [
    (1 - 2 * (y * y + z * z)) * sx,
    2 * (x * y + z * w) * sx,
    2 * (x * z - y * w) * sx,
    0,
    2 * (x * y - z * w) * sy,
    (1 - 2 * (x * x + z * z)) * sy,
    2 * (y * z + x * w) * sy,
    0,
    2 * (x * z + y * w) * sz,
    2 * (y * z - x * w) * sz,
    (1 - 2 * (x * x + y * y)) * sz,
    0,
    tx,
    ty,
    tz,
    1,
  ];
}

const INDEX_READERS: Record<number, [bytes: number, read: (v: DataView, o: number) => number]> = {
  5121: [1, (v, o) => v.getUint8(o)],
  5123: [2, (v, o) => v.getUint16(o, true)],
  5125: [4, (v, o) => v.getUint32(o, true)],
};

/** Reads geometry from a self-contained GLB. glTF is y-up; the tunnel is z-up, nose towards -x. */
function parseGlb(view: DataView): Mesh {
  const jsonLength = view.getUint32(12, true);
  const json = JSON.parse(
    new TextDecoder().decode(new Uint8Array(view.buffer, view.byteOffset + 20, jsonLength)),
  );
  if ((json.extensionsRequired ?? []).some((e: string) => /draco|meshopt/i.test(e))) {
    throw new Error("Compressed GLB files are not supported. Export without compression");
  }
  const binary = 20 + jsonLength + 8;
  const locate = (id: number, size: number): { at: (i: number) => number; count: number } => {
    const acc = json.accessors[id];
    const bv = json.bufferViews[acc.bufferView];
    const base = binary + (bv.byteOffset ?? 0) + (acc.byteOffset ?? 0);
    const stride = bv.byteStride ?? size;
    return { at: (i) => base + i * stride, count: acc.count };
  };
  const positions: number[] = [];
  const indices: number[] = [];

  const visit = (id: number, parent: Mat4, depth: number): void => {
    if (depth > 64) throw new Error("The model's node hierarchy is too deep");
    const node: GltfNode = json.nodes[id];
    const m = multiply(parent, localMatrix(node));
    for (const prim of node.mesh === undefined ? [] : json.meshes[node.mesh].primitives) {
      if ((prim.mode ?? 4) !== 4) continue;
      const first = positions.length / 3;
      const pos = locate(prim.attributes.POSITION, 12);
      for (let i = 0; i < pos.count; i++) {
        const p = [0, 4, 8].map((o) => view.getFloat32(pos.at(i) + o, true));
        const w = [0, 1, 2].map((a) => m[a] * p[0] + m[4 + a] * p[1] + m[8 + a] * p[2] + m[12 + a]);
        // glTF models face +z with +y up.
        positions.push(-w[2], -w[0], w[1]);
      }
      if (prim.indices === undefined) {
        for (let i = 0; i < pos.count; i++) indices.push(first + i);
        continue;
      }
      const reader = INDEX_READERS[json.accessors[prim.indices].componentType];
      const idx = locate(prim.indices, reader[0]);
      for (let i = 0; i < idx.count; i++) indices.push(first + reader[1](view, idx.at(i)));
    }
    for (const child of node.children ?? []) visit(child, m, depth + 1);
  };
  const roots: number[] = json.scenes?.[json.scene ?? 0]?.nodes ?? [0];
  for (const root of roots) visit(root, IDENTITY, 0);
  return { positions: Float32Array.from(positions), indices: Uint32Array.from(indices) };
}
