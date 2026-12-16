import type { Gpu } from "@tunnel/gpu";
import { openGpu } from "@tunnel/gpu/node";
import { beforeAll, describe, expect, it } from "vitest";
import {
  type Body,
  BodyPlacer,
  bodyFromMesh,
  bodyFromSdf,
  eulerToMatrix,
  FAMILIES,
  type Mesh,
  parseMesh,
  placementOf,
  randomRotation,
  rng,
} from "../src/index.ts";

const CUBE: Mesh = {
  positions: Float32Array.from([
    0, 0, 0, 2, 0, 0, 2, 2, 0, 0, 2, 0, 0, 0, 2, 2, 0, 2, 2, 2, 2, 0, 2, 2,
  ]),
  indices: Uint32Array.from([
    0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 2, 3, 7, 2, 7, 6, 1, 2, 6, 1, 6, 5, 3, 0,
    4, 3, 4, 7,
  ]),
};

const bytes = (text: string): ArrayBuffer => new TextEncoder().encode(text).buffer as ArrayBuffer;

function binaryStl({ positions, indices }: Mesh): ArrayBuffer {
  const view = new DataView(new ArrayBuffer(84 + (indices.length / 3) * 50));
  new TextEncoder().encodeInto("solid but binary", new Uint8Array(view.buffer));
  view.setUint32(80, indices.length / 3, true);
  indices.forEach((v, i) => {
    const at = 84 + Math.floor(i / 3) * 50 + 12 + (i % 3) * 12;
    for (let a = 0; a < 3; a++) view.setFloat32(at + a * 4, positions[v * 3 + a], true);
  });
  return view.buffer as ArrayBuffer;
}

describe("reading files", () => {
  it("reads binary STL even when the header says solid", () => {
    const mesh = parseMesh(binaryStl(CUBE));
    expect(mesh.positions.length / 3).toBe(8);
    expect(mesh.indices.length / 3).toBe(12);
  });

  it("reads OBJ with quads, texture indices and negative references", () => {
    const text = `v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 0 0 1\nf 1/1 2/2 3/3 4/4\nf -1 -5 -4\nf 5 2 3\n`;
    expect(parseMesh(bytes(text)).indices.length / 3).toBe(4);
  });

  it("explains what is wrong with unusable files", () => {
    expect(() => parseMesh(bytes("this is certainly not a model"))).toThrow(/STL, OBJ or GLB/);
    expect(() => parseMesh(new ArrayBuffer(3))).toThrow(/STL, OBJ or GLB/);
    expect(() => parseMesh(bytes("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 9\n"))).toThrow(
      /four triangles/,
    );
  });
});

describe("rotations", () => {
  it("are proper rotations", () => {
    const r = rng(3);
    for (const m of [eulerToMatrix({ pitch: 20, yaw: -35, roll: 70 }), randomRotation(r)]) {
      const determinant =
        m[0] * (m[4] * m[8] - m[5] * m[7]) -
        m[1] * (m[3] * m[8] - m[5] * m[6]) +
        m[2] * (m[3] * m[7] - m[4] * m[6]);
      expect(determinant).toBeCloseTo(1, 6);
    }
  });

  it("lift the nose for positive pitch", () => {
    const m = eulerToMatrix({ pitch: 10, yaw: 0, roll: 0 });
    expect(-m[6]).toBeGreaterThan(0.1);
  });
});

describe("shapes in the tunnel", () => {
  let gpu: Gpu;
  beforeAll(async () => {
    gpu = await openGpu();
  });

  const frontalArea = async (body: Body, yaw: number): Promise<number> => {
    const grid = { nx: 128, ny: 64, nz: 64 };
    const placer = await BodyPlacer.create(gpu, grid, [40, 32, 32]);
    const sdf = gpu.storage("sdf", 128 * 64 * 64 * 4);
    placer.setBody(body);
    placer.write(sdf, placementOf(body), eulerToMatrix({ pitch: 0, yaw, roll: 0 }));
    return placer.frontalArea();
  };

  it("keep volume and silhouette, whatever the units of the file", async () => {
    for (const unit of [1, 1000]) {
      const body = await bodyFromMesh(gpu, {
        ...CUBE,
        positions: CUBE.positions.map((v) => v * unit + 7),
      });
      const side = 2 * 0.86;
      expect(body.volume / side ** 3).toBeCloseTo(1, 1);
      const cells = side * placementOf(body).scale;
      expect((await frontalArea(body, 0)) / cells ** 2).toBeCloseTo(1, 1);
      // Edge-on, the grid trims the two sharp corners a little. The solver sees the same shape.
      const edgeOn = (await frontalArea(body, 45)) / cells ** 2 / Math.SQRT2;
      expect(edgeOn).toBeGreaterThan(0.93);
      expect(edgeOn).toBeLessThan(1.02);
    }
  });

  it("stay solid when the mesh is inside out or has a hole", async () => {
    const inverted = { ...CUBE, indices: CUBE.indices.slice().reverse() };
    const holed = { ...CUBE, indices: CUBE.indices.slice(3) };
    for (const mesh of [inverted, holed]) {
      const body = await bodyFromMesh(gpu, mesh);
      expect(body.volume).toBeGreaterThan(0.85 * 1.72 ** 3);
      expect(body.shell).toBe(false);
    }
  });

  it("turn a flat sheet into a thin shell instead of nothing", async () => {
    const sheet = { positions: CUBE.positions, indices: Uint32Array.from([0, 1, 2, 0, 2, 3]) };
    const body = await bodyFromMesh(gpu, sheet);
    expect(body.shell).toBe(true);
    expect(body.volume).toBeGreaterThan(0);
  });

  it("never touch the walls, for any family in any attitude", async () => {
    for (const family of FAMILIES) {
      const body = await bodyFromSdf(gpu, family.make(rng(11)));
      const { length } = placementOf(body);
      expect(length).toBeGreaterThan(14);
      expect(length).toBeLessThanOrEqual(48);
    }
  });
});
