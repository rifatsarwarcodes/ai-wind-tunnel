import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { makeCase } from "../src/cases.ts";
import { type FlowCase, readFlow, writeFlow } from "../src/flow-file.ts";

/** A small case with a formula simple enough to repeat in training/tests/test_data.py. */
function sample(): FlowCase {
  const [nx, ny, nz] = [8, 6, 4];
  const n = nx * ny * nz;
  const sdf = new Float32Array(n);
  const field = new Float32Array(n * 4);
  for (let i = 0; i < n; i++) {
    const x = i % nx;
    const y = Math.floor(i / nx) % ny;
    const z = Math.floor(i / (nx * ny));
    sdf[i] = x - 3.5 + 0.25 * y;
    field.set([1 - 0.125 * x, 0.25 * y, 0 - 0.5 * z, x * 0.5 - 2], i * 4);
  }
  return {
    header: {
      id: "sample-00000",
      split: "train",
      family: "box",
      dims: [nx, ny, nz],
      reynolds: 120,
      length: 24,
      area: 100,
      coefficients: [1.5, -0.25, 0.5],
      steady: true,
      steps: 3000,
      seconds: 1,
    },
    sdf,
    field,
  };
}

describe("flow files", () => {
  it("survive a round trip", () => {
    const path = join(mkdtempSync(join(tmpdir(), "flow-")), "sample.flow");
    const original = sample();
    writeFlow(path, original);
    expect(readFlow(path)).toEqual(original);
  });

  it("match the copy that the Python reader is tested with", () => {
    const shared = new URL("../../../training/tests/sample.flow", import.meta.url);
    if (process.env.UPDATE_FIXTURES) writeFlow(shared.pathname, sample());
    expect(readFlow(shared.pathname)).toEqual(sample());
  });

  it("reject other files", () => {
    const path = join(mkdtempSync(join(tmpdir(), "flow-")), "wrong.flow");
    writeFileSync(path, readFileSync(new URL(import.meta.url)));
    expect(() => readFlow(path)).toThrow(/not a flow file/);
  });
});

describe("cases", () => {
  it("are the same every time", () => {
    const [a, b] = [makeCase("train", 41), makeCase("train", 41)];
    expect(a.reynolds).toBe(b.reynolds);
    expect(a.rotation).toEqual(b.rotation);
    expect(a.shape(0.1, 0.2, 0.3)).toBe(b.shape(0.1, 0.2, 0.3));
  });

  it("differ between splits and never mix familiar with unfamiliar families", () => {
    expect(makeCase("train", 5).reynolds).not.toBe(makeCase("test", 5).reynolds);
    const families = (split: "train" | "unfamiliar"): Set<string> =>
      new Set(Array.from({ length: 40 }, (_, i) => makeCase(split, i).family));
    const overlap = [...families("train")].filter((f) => families("unfamiliar").has(f));
    expect(overlap).toEqual([]);
  });

  it("cover the Reynolds range evenly on a log scale", () => {
    const values = Array.from({ length: 400 }, (_, i) => makeCase("train", i).reynolds);
    expect(Math.min(...values)).toBeGreaterThanOrEqual(20);
    expect(Math.max(...values)).toBeLessThanOrEqual(300);
    const below = values.filter((v) => v < Math.sqrt(20 * 300)).length / values.length;
    expect(below).toBeGreaterThan(0.42);
    expect(below).toBeLessThan(0.58);
  });
});
