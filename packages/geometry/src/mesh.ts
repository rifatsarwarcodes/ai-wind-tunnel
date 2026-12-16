export interface Mesh {
  /** xyz per vertex. */
  positions: Float32Array;
  /** Three vertex indices per triangle. */
  indices: Uint32Array;
}

export const triangleCount = (m: Mesh): number => m.indices.length / 3;

export function meshBounds({ positions }: Mesh): { min: number[]; max: number[] } {
  const min = [Infinity, Infinity, Infinity];
  const max = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < positions.length; i++) {
    const a = i % 3;
    if (positions[i] < min[a]) min[a] = positions[i];
    if (positions[i] > max[a]) max[a] = positions[i];
  }
  return { min, max };
}

/** Welds a triangle soup (nine floats per triangle) and drops triangles that collapse. */
export function meshFromSoup(soup: Float32Array, cell = 0): Mesh {
  const ids = new Map<string, number>();
  const sums: number[] = [];
  const counts: number[] = [];
  const remap = new Uint32Array(soup.length / 3);
  for (let v = 0; v < remap.length; v++) {
    const p = [soup[v * 3], soup[v * 3 + 1], soup[v * 3 + 2]];
    const key = cell > 0 ? p.map((c) => Math.floor(c / cell)).join() : p.join();
    let id = ids.get(key);
    if (id === undefined) {
      id = counts.length;
      ids.set(key, id);
      sums.push(0, 0, 0);
      counts.push(0);
    }
    for (let a = 0; a < 3; a++) sums[id * 3 + a] += p[a];
    counts[id] += 1;
    remap[v] = id;
  }
  const indices: number[] = [];
  for (let t = 0; t < remap.length; t += 3) {
    const [a, b, c] = [remap[t], remap[t + 1], remap[t + 2]];
    if (a !== b && b !== c && a !== c) indices.push(a, b, c);
  }
  return {
    positions: Float32Array.from(sums, (s, i) => s / counts[Math.floor(i / 3)]),
    indices: Uint32Array.from(indices),
  };
}

const toSoup = ({ positions, indices }: Mesh): Float32Array => {
  const soup = new Float32Array(indices.length * 3);
  for (let i = 0; i < indices.length; i++) {
    soup.set(positions.subarray(indices[i] * 3, indices[i] * 3 + 3), i * 3);
  }
  return soup;
};

/**
 * Simplifies by vertex clustering until at most `limit` triangles remain. Clusters start far below
 * the solver's cell size, so detail that disappears here was invisible to the flow anyway.
 */
export function simplify(mesh: Mesh, limit: number): Mesh {
  if (triangleCount(mesh) <= limit) return mesh;
  const soup = toSoup(mesh);
  const { min, max } = meshBounds(mesh);
  const extent = Math.max(...max.map((v, a) => v - min[a]));
  for (let cell = extent / 256; ; cell *= 1.25) {
    const out = meshFromSoup(soup, cell);
    if (triangleCount(out) <= limit) return out;
  }
}
