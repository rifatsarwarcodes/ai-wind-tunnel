import { conformalQuantile, leastSquares, quantile } from "./statistics.ts";

/**
 * Turns raw signals into statements about the actual error.
 *
 * Two stages have their own calibration. `predicted` uses what the network says about itself.
 * `audited` adds how far the real solver moved the prediction when it was allowed to run on it.
 */
export type Stage = "predicted" | "audited";

/** Signals available for a case without knowing the true answer. All relative to inlet speed. */
export interface CaseEvidence {
  /** Error the network expects, root mean square over the region around the body. */
  expected: number;
  /** How much symmetric views of the same case disagree. */
  disagreement: number;
  /** How far the solver moved the flow during the audit. Only known once audited. */
  drift?: number;
}

/** A solved case, used to learn how the signals relate to real errors. */
export interface CalibrationCase {
  evidence: Required<CaseEvidence>;
  /** True error of the field shown at each stage. */
  error: Record<Stage, number>;
  /** |predicted - true| / true drag at each stage. */
  dragError: Record<Stage, number>;
  /** 90 % quantile over cells of |error| / local doubt, at each stage. */
  localScore: Record<Stage, number>;
}

export interface StageCalibration {
  /** log(error) ≈ weights · [1, log signals...] */
  weights: number[];
  /** Added to the log estimate, this makes it an upper bound that holds `coverage` of the time. */
  errorMargin: number;
  /** Relative drag error not exceeded `coverage` of the time. */
  dragMargin: number;
  /** Multiplies the local doubt map so it bounds the error in 90 % of cells. */
  localFactor: number;
  /** Largest estimate seen during calibration; beyond it the bounds have no statistical basis. */
  limit: number;
  /** Typical estimate, for judging whether a case is ordinary. */
  typical: number;
}

export interface Calibration {
  coverage: number;
  cases: number;
  stages: Record<Stage, StageCalibration>;
}

const signals = (e: CaseEvidence, stage: Stage): number[] => {
  const own = [Math.log(e.expected + 1e-6), Math.log(e.disagreement + 1e-6)];
  if (stage === "predicted") return own;
  if (e.drift === undefined) throw new Error("An audited judgement needs the drift");
  return [...own, Math.log(e.drift + 1e-6)];
};

const estimate = (weights: readonly number[], e: CaseEvidence, stage: Stage): number =>
  signals(e, stage).reduce((s, v, i) => s + v * weights[i + 1], weights[0]);

/**
 * Half of the cases fit the estimator and the other half, unseen by the fit, measure its margins.
 * Reusing the same cases for both would make the bounds look better than they are.
 *
 * The unit of calibration is a whole case. Cells within a flow are strongly correlated, so counting
 * them as separate samples would claim far more evidence than exists.
 */
export function calibrate(cases: readonly CalibrationCase[], coverage = 0.9): Calibration {
  const fit = cases.filter((_, i) => i % 2 === 0);
  const held = cases.filter((_, i) => i % 2 === 1);
  const stage = (name: Stage): StageCalibration => {
    const weights = leastSquares(
      fit.map((c) => signals(c.evidence, name)),
      fit.map((c) => Math.log(c.error[name])),
    );
    const guesses = held.map((c) => estimate(weights, c.evidence, name));
    const misses = held.map((c, i) => Math.log(c.error[name]) - guesses[i]);
    return {
      weights,
      errorMargin: conformalQuantile(misses, coverage),
      dragMargin: conformalQuantile(
        held.map((c) => c.dragError[name]),
        coverage,
      ),
      localFactor: conformalQuantile(
        held.map((c) => c.localScore[name]),
        coverage,
      ),
      limit: Math.exp(Math.max(...guesses)),
      typical: Math.exp(quantile(guesses, 0.5)),
    };
  };
  return {
    coverage,
    cases: cases.length,
    stages: { predicted: stage("predicted"), audited: stage("audited") },
  };
}

export interface Judgement {
  stage: Stage;
  /** Best guess of the field's error, relative to inlet speed. */
  error: number;
  /** The error stays below this in `coverage` of comparable cases. */
  bound: number;
  /** Relative half-width of the drag interval. */
  dragMargin: number;
  /**
   * ordinary: like the bulk of calibration cases. doubtful: worse than most. unfamiliar: worse than
   * anything in calibration, so the bounds no longer carry a promise.
   */
  verdict: "ordinary" | "doubtful" | "unfamiliar";
}

const DOUBTFUL = 1.6;

export function judge(calibration: Calibration, evidence: CaseEvidence): Judgement {
  const stage: Stage = evidence.drift === undefined ? "predicted" : "audited";
  const c = calibration.stages[stage];
  const error = Math.exp(estimate(c.weights, evidence, stage));
  return {
    stage,
    error,
    bound: error * Math.exp(c.errorMargin),
    dragMargin: c.dragMargin,
    verdict:
      error > c.limit ? "unfamiliar" : error > DOUBTFUL * c.typical ? "doubtful" : "ordinary",
  };
}
