import { readFileSync } from "node:fs";
import { bodyFromSdf, eulerToMatrix, GALLERY } from "@tunnel/geometry";
import type { Gpu } from "@tunnel/gpu";
import { openGpu } from "@tunnel/gpu/node";
import { FieldComparer, TUNNEL } from "@tunnel/solver";
import { beforeAll, describe, expect, it } from "vitest";
import { type Pose, WindTunnel } from "../src/index.ts";

// Small random weights: useless as a predictor, which makes it a good test of the safety net.
const raw = readFileSync(new URL("../../surrogate/test/fixture.safetensors", import.meta.url));
const model = raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength) as ArrayBuffer;
const level: Pose = { rotation: eulerToMatrix({ pitch: 0, yaw: 0, roll: 0 }), reynolds: 60 };

describe("a case in the tunnel", () => {
  let gpu: Gpu;
  let tunnel: WindTunnel;

  beforeAll(async () => {
    gpu = await openGpu();
    tunnel = await WindTunnel.create(gpu, model);
    const sphere = GALLERY.find((g) => g.id === "sphere");
    if (!sphere) throw new Error("The gallery has lost its sphere");
    tunnel.setBody(await bodyFromSdf(gpu, sphere.sdf));
    await tunnel.setPose(level);
  });

  it("only judges predictions that had the chance to contradict themselves", async () => {
    expect((await tunnel.predict("quick")).judgement).toBeUndefined();
    expect((await tunnel.predict("quick")).evidence.disagreement).toBe(0);
    expect((await tunnel.predict("careful")).evidence.disagreement).toBeGreaterThan(0);
  });

  it("leaves the display alone while sweeping", async () => {
    await tunnel.predict("quick");
    const before = await gpu.readF32(tunnel.flow);
    const results = [];
    for await (const c of tunnel.sweep([level, { ...level, reynolds: 120 }])) results.push(c);
    expect(results).toHaveLength(2);
    expect(await gpu.readF32(tunnel.flow)).toEqual(before);
    await tunnel.setPose(level);
  });

  it("exposes a bad prediction", async () => {
    await tunnel.predict("careful");
    expect((await tunnel.audit()).evidence.drift).toBeGreaterThan(0.05);
  });

  // A full solve takes seconds on a GPU and many minutes on the software driver in CI.
  it.skipIf(process.env.CI)("ends at the right answer even after a bad prediction", async () => {
    await tunnel.predict("careful");
    const predicted = gpu.storage("predicted", tunnel.flow.size);
    gpu.submit((e) => e.copyBufferToBuffer(tunnel.flow, 0, predicted, 0, predicted.size));

    let last: Awaited<ReturnType<ReturnType<typeof tunnel.verify>["next"]>>["value"];
    for await (const progress of tunnel.verify()) last = progress;
    expect(last?.state).toBe("steady");
    // In open air Schiller and Naumann give 1.40 at Re 60. The walls of this tunnel add 17 %.
    expect(last?.coefficients[0]).toBeGreaterThan(1.6);
    expect(last?.coefficients[0]).toBeLessThan(1.68);
    const comparer = await FieldComparer.create(gpu, TUNNEL);
    const moved = await comparer.distance(predicted, tunnel.flow, tunnel.sdf);
    expect(moved.velocity).toBeGreaterThan(0.05);
  });

  it("stops verifying when asked", async () => {
    await tunnel.predict("quick");
    const abort = new AbortController();
    const seen: number[] = [];
    for await (const { steps } of tunnel.verify(abort.signal)) {
      seen.push(steps);
      abort.abort();
    }
    expect(seen).toHaveLength(1);
  });
});
