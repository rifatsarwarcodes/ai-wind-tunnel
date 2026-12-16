import { rng } from "@tunnel/geometry";
import { describe, expect, it } from "vitest";
import {
  auroc,
  type CalibrationCase,
  calibrate,
  conformalQuantile,
  judge,
  quantile,
  spearman,
} from "../src/index.ts";

describe("statistics", () => {
  it("refuses to promise coverage without enough evidence", () => {
    expect(conformalQuantile([1, 2, 3], 0.9)).toBe(Number.POSITIVE_INFINITY);
    expect(conformalQuantile([1, 2, 3, 4, 5, 6, 7, 8, 9], 0.9)).toBe(9);
  });

  it("ranks with ties", () => {
    expect(spearman([1, 2, 3, 4], [10, 20, 30, 40])).toBeCloseTo(1);
    expect(spearman([1, 2, 3, 4], [4, 3, 2, 1])).toBeCloseTo(-1);
    expect(auroc([0.1, 0.9, 0.5, 0.5], [false, true, true, false])).toBeCloseTo(0.875);
    expect(quantile([5, 1, 3], 0.5)).toBe(3);
  });
});

/** Cases whose error follows the drift, with skewed noise the calibration knows nothing about. */
function population(seed: number, count: number, shift = 1): CalibrationCase[] {
  const r = rng(seed);
  return Array.from({ length: count }, () => {
    const error = 0.02 * Math.exp(0.5 * r.normal()) * shift;
    const noise = (): number => Math.exp(0.3 * r.normal() ** 2 - 0.15);
    const audited = error * 0.4 * noise();
    return {
      evidence: {
        expected: error * noise(),
        disagreement: error * noise(),
        drift: error * noise(),
      },
      error: { predicted: error, audited },
      dragError: { predicted: error * noise(), audited: audited * noise() },
      localScore: { predicted: noise(), audited: noise() },
    };
  });
}

describe("calibrated judgements", () => {
  it("cover new cases at the promised rate", () => {
    let hits = 0;
    let total = 0;
    for (let trial = 0; trial < 60; trial++) {
      const calibration = calibrate(population(trial, 160));
      for (const c of population(10_000 + trial, 50)) {
        const { bound } = judge(calibration, c.evidence);
        hits += c.error.audited <= bound ? 1 : 0;
        total += 1;
      }
    }
    const rate = hits / total;
    expect(rate).toBeGreaterThan(0.885);
    expect(rate).toBeLessThan(0.94);
  });

  it("say so when a case lies beyond everything calibrated", () => {
    const calibration = calibrate(population(1, 160));
    const [strange] = population(2, 1, 50);
    expect(judge(calibration, strange.evidence).verdict).toBe("unfamiliar");
  });

  it("tell predictions and audits apart", () => {
    const calibration = calibrate(population(1, 160));
    const { drift: _, ...before } = population(3, 1)[0].evidence;
    expect(judge(calibration, before).stage).toBe("predicted");
  });
});
