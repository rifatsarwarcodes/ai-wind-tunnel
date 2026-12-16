import type { Mesh } from "./mesh.ts";

/**
 * Extracts the zero surface of a sampled distance field (naive surface nets). `sdf` is x-fastest
 * with `n` samples per side; vertices are returned in sample coordinates.
 */
export function surfaceNets(sdf: Float32Array, n: number): Mesh {
  const at = (x: number, y: number, z: number): number => sdf[x + n * (y + n * z)];
  const vertex = new Int32Array(n * n * n).fill(-1);
  const positions: number[] = [];
  for (let z = 0; z < n - 1; z++) {
    for (let y = 0; y < n - 1; y++) {
      for (let x = 0; x < n - 1; x++) {
        const sum = [0, 0, 0];
        let hits = 0;
        for (let axis = 0; axis < 3; axis++) {
          const [b, c] = [(axis + 1) % 3, (axis + 2) % 3];
          for (let k = 0; k < 4; k++) {
            const p = [x, y, z];
            p[b] += k & 1;
            p[c] += k >> 1;
            const q = [...p];
            q[axis] += 1;
            const v0 = at(p[0], p[1], p[2]);
            const v1 = at(q[0], q[1], q[2]);
            if (v0 <= 0 === v1 <= 0) continue;
            p[axis] += v0 / (v0 - v1);
            for (let a = 0; a < 3; a++) sum[a] += p[a];
            hits += 1;
          }
        }
        if (hits === 0) continue;
        vertex[x + n * (y + n * z)] = positions.length / 3;
        positions.push(sum[0] / hits, sum[1] / hits, sum[2] / hits);
      }
    }
  }
  const indices: number[] = [];
  const step = [1, n, n * n];
  for (let z = 1; z < n - 1; z++) {
    for (let y = 1; y < n - 1; y++) {
      for (let x = 1; x < n - 1; x++) {
        const i = x + n * (y + n * z);
        for (let axis = 0; axis < 3; axis++) {
          const inside = sdf[i] <= 0;
          if (inside === sdf[i + step[axis]] <= 0) continue;
          const [b, c] = [step[(axis + 1) % 3], step[(axis + 2) % 3]];
          const quad = [vertex[i - b - c], vertex[i - c], vertex[i], vertex[i - b]];
          if (!inside) quad.reverse();
          indices.push(quad[0], quad[1], quad[2], quad[0], quad[2], quad[3]);
        }
      }
    }
  }
  return { positions: Float32Array.from(positions), indices: Uint32Array.from(indices) };
}
