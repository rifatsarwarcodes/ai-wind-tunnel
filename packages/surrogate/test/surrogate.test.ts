import { readFileSync } from "node:fs";
import { openGpu } from "@tunnel/gpu/node";
import { beforeAll, describe, expect, it } from "vitest";
import { type Prediction, parseSafetensors, Surrogate } from "../src/index.ts";

const raw = readFileSync(new URL("./fixture.safetensors", import.meta.url));
const data = raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength) as ArrayBuffer;
const expected = parseSafetensors(data);
const [nx, ny, nz] = JSON.parse(expected.metadata.dims);

interface Run {
  flow: Float32Array;
  doubt: Float32Array;
  prediction: Prediction;
}

/** Largest absolute difference between a packed GPU channel and a PyTorch channel. */
function worst(actual: Float32Array, channel: number, name: string, row: number, offset = 0) {
  const values = expected.get(name);
  const perRow = expected.shape(name)[1];
  const sdf = expected.get("sdf");
  let max = 0;
  for (let i = 0; i < perRow; i++) {
    const cell = i * 7;
    if (sdf[cell] <= 0) continue;
    max = Math.max(max, Math.abs(actual[cell * 4 + channel] - values[row * perRow + i] - offset));
  }
  return max;
}

describe("the browser runtime matches PyTorch", () => {
  let one: Run;
  let eight: Run;

  beforeAll(async () => {
    const gpu = await openGpu();
    const sdf = gpu.storage("sdf", nx * ny * nz * 4);
    gpu.write(sdf, expected.get("sdf"));
    const net = await Surrogate.create(gpu, data, { nx, ny, nz }, sdf);
    const run = async (views: number): Promise<Run> => ({
      prediction: await net.predict(6.5, 80, views),
      flow: await gpu.readF32(net.flow),
      doubt: await gpu.readF32(net.doubt),
    });
    one = await run(1);
    eight = await run(8);
  });

  it("for a single view", () => {
    for (let c = 0; c < 4; c++) {
      expect(worst(one.flow, c, "fields", c, c === 0 ? 1 : 0)).toBeLessThan(2e-3);
    }
    const force = expected.get("force");
    expect(Math.log(one.prediction.coefficients[0])).toBeCloseTo(force[0], 3);
    expect(one.prediction.coefficients[1]).toBeCloseTo(force[1], 3);
    expect(one.prediction.coefficients[2]).toBeCloseTo(force[2], 3);
    expect(one.prediction.disagreement).toEqual([0, 0, 0]);
  });

  it("for the average over all eight symmetries", () => {
    for (let c = 0; c < 4; c++) {
      expect(worst(eight.flow, c, "mean.flow", c, c === 0 ? 1 : 0)).toBeLessThan(2e-3);
    }
    expect(worst(eight.doubt, 0, "mean.expected", 0)).toBeLessThan(5e-3);
    expect(worst(eight.doubt, 1, "mean.expected", 1)).toBeLessThan(5e-3);
    expect(worst(eight.doubt, 2, "mean.spread", 0)).toBeLessThan(5e-3);
    const force = expected.get("mean.force");
    expect(Math.log(eight.prediction.coefficients[0])).toBeCloseTo(force[0], 3);
    expect(eight.prediction.coefficients[1]).toBeCloseTo(force[1], 3);
  });
});
