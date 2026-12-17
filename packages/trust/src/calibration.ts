import { conformalQuantile, leastSquares, quantile } from "./statistics.ts";

/**
 * Turns raw signals into statements about the actual error.
 *
 * Two stages have their own calibration. Until a prediction is checked, the network's doubt about
 * itself is all there is. After the audit that doubt is ignored: what counts is how fast the real
 * solver is still moving the flow.
 */
export type Stage = "predicted" | "audited";

/** Signals available for a case without knowing the true answer. Velocities relative to inlet. */
export interface CaseEvidence {
  /** Velocity error the network expects, root mean square over the region around the body. */
  expected: number;
  /** How much symmetric views of the same case disagree, likewise. */
  disagreement: number;
  /** Relative drag error the network expects, combined with the disagreement between views. */
  dragDoubt: number;
  /** How far the solver moved the prediction in total. This is how wrong the prediction was. */
  drift?: number;
  /** How far it still moved in the last quarter of the audit. This is how wrong it may still be. */
  pace?: number;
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
  /** log(error) ≈ offset + slope · log(signal) */
  offset: number;
  slope: number;
  /** Added to the log estimate, this makes it an upper bound that holds `coverage` of the time. */
  errorMargin: number;
  /** Multiplies the drag signal to give a relative error not exceeded `coverage` of the time. */
  dragFactor: number;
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

const FLOOR = 1e-6;

/**
 * One signal per stage. Combining all of them fits the calibration cases slightly better, but with
 * correlated signals the weights take on opposite signs and extrapolate wildly to strange shapes.
 */
const signal = (e: CaseEvidence, stage: Stage): { flow: number; drag: number } => {
  if (stage === "predicted") {
    return { flow: Math.hypot(e.expected, e.disagreement) + FLOOR, drag: e.dragDoubt + FLOOR };
  }
  if (e.pace === undefined) throw new Error("An audited judgement needs the pace");
  return { flow: e.pace + FLOOR, drag: e.pace + FLOOR };
};

const estimate = (c: { offset: number; slope: number }, e: CaseEvidence, stage: Stage): number =>
  c.offset + c.slope * Math.log(signal(e, stage).flow);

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
    const [offset, slope] = leastSquares(
      fit.map((c) => [Math.log(signal(c.evidence, name).flow)]),
      fit.map((c) => Math.log(c.error[name])),
    );
    const guesses = held.map((c) => estimate({ offset, slope }, c.evidence, name));
    const misses = held.map((c, i) => Math.log(c.error[name]) - guesses[i]);
    return {
      offset,
      slope,
      errorMargin: conformalQuantile(misses, coverage),
      dragFactor: conformalQuantile(
        held.map((c) => c.dragError[name] / signal(c.evidence, name).drag),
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
   * ordinary: like the bulk of calibration cases, or so good that it does not matter. doubtful: worse
   * than most. unfamiliar: worse than anything in calibration, so the bounds carry no promise.
   */
  verdict: "ordinary" | "doubtful" | "unfamiliar";
}

const DOUBTFUL = 1.6;
/** Nobody needs a warning about an error below 1 % of the wind speed. */
const HARMLESS = 0.01;

export function judge(calibration: Calibration, evidence: CaseEvidence): Judgement {
  const stage: Stage = evidence.pace === undefined ? "predicted" : "audited";
  const c = calibration.stages[stage];
  const error = Math.exp(estimate(c, evidence, stage));
  const bound = error * Math.exp(c.errorMargin);
  const doubtful = error > DOUBTFUL * c.typical && bound > HARMLESS;
  return {
    stage,
    error,
    bound,
    dragMargin: c.dragFactor * signal(evidence, stage).drag,
    verdict: error > c.limit ? "unfamiliar" : doubtful ? "doubtful" : "ordinary",
  };
}
