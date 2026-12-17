import { writeFileSync } from "node:fs";
import {
  type Calibration,
  type CalibrationCase,
  calibrate,
  type Judgement,
  judge,
  quantile,
  spearman,
} from "@tunnel/trust";
import { type Evaluation, readEvaluations } from "./evaluate.ts";

/** The audit length the product uses; other lengths are evaluated for comparison only. */
const PRODUCT_AUDIT = 500;

const audited = (e: Evaluation, steps = PRODUCT_AUDIT): Evaluation["audits"][number] => {
  const found = e.audits.find((a) => a.steps === steps);
  if (!found) throw new Error(`${e.id} has no audit of ${steps} steps`);
  return found;
};

const toCalibrationCase = (e: Evaluation): CalibrationCase => {
  const { evidence, error } = audited(e);
  return {
    evidence,
    error: { predicted: e.predicted.near, audited: error.near },
    dragError: { predicted: e.predicted.drag, audited: error.drag },
    localScore: { predicted: e.predicted.local, audited: error.local },
  };
};

/** Learns the error margins from the calibration split and writes them for the studio. */
export function writeCalibration(source: string, out: string): Calibration {
  const calibration = calibrate(readEvaluations(source).map(toCalibrationCase));
  writeFileSync(out, `${JSON.stringify(calibration, null, 2)}\n`);
  return calibration;
}

const percent = (v: number, digits = 1): string => `${(100 * v).toFixed(digits)} %`;
const median = (v: number[]): number => quantile(v, 0.5);
const table = (head: string[], rows: string[][]): string =>
  [head, head.map(() => "---"), ...rows].map((r) => `| ${r.join(" | ")} |`).join("\n");

/** Accuracy, honesty and speed on cases the model and its calibration have never seen. */
export function report(
  splits: { name: string; path: string }[],
  baseline: string | undefined,
  calibration: Calibration,
): string {
  const sets = splits.map(({ name, path }) => ({ name, cases: readEvaluations(path) }));
  const out: string[] = [];

  out.push("### Accuracy", "");
  const line = (
    label: string,
    cases: Evaluation[],
    pick: (e: Evaluation) => { near: number; drag: number },
  ): string[] => {
    const near = cases.map((e) => pick(e).near);
    const drag = cases.map((e) => pick(e).drag);
    return [
      label,
      percent(median(near)),
      percent(quantile(near, 0.9)),
      percent(median(drag)),
      percent(quantile(drag, 0.9)),
    ];
  };
  const head = [
    "",
    "Flow error, median",
    "90th percentile",
    "Drag error, median",
    "90th percentile",
  ];
  for (const { name, cases } of sets) {
    const rows = [
      line("AI prediction", cases, (e) => e.predicted),
      ...[250, 500, 1000].map((n) =>
        line(`after a ${n}-step audit`, cases, (e) => audited(e, n).error),
      ),
    ];
    if (baseline && name === sets[0].name) {
      const cold = readEvaluations(baseline);
      rows.push(
        ...[250, 500, 1000].map((n) =>
          line(`no AI: ${n} steps from rest`, cold, (e) => audited(e, n).error),
        ),
      );
    }
    out.push(`**${name}** (${cases.length} cases)`, "", table(head, rows), "");
  }

  out.push("### Does it know when it is wrong?", "");
  out.push(
    "Rank correlation between each signal and a true error. 1 means the signal sorts the cases perfectly from best to worst.",
    "",
  );
  const everyone = { name: "both together", cases: sets.flatMap((s) => s.cases) };
  const groups = [...sets, everyone];
  const ranking = (
    target: (e: Evaluation) => number,
    signals: [string, (e: Evaluation) => number][],
  ): string[][] =>
    signals.map(([label, signal]) => [
      label,
      ...groups.map(({ cases }) => spearman(cases.map(signal), cases.map(target)).toFixed(2)),
    ]);
  const names = groups.map((g) => g.name);
  const evidence = (e: Evaluation) => audited(e).evidence;
  out.push(
    table(
      ["Signal for the error of the **prediction**", ...names],
      ranking(
        (e) => e.predicted.near,
        [
          ["Equation residual, finite differences (usual approach)", (e) => e.residual.predicted],
          ["Disagreement between symmetric views", (e) => evidence(e).disagreement],
          ["Error the network expects", (e) => evidence(e).expected],
          ["**Solver drift, 250 steps**", (e) => audited(e, 250).evidence.drift],
          ["**Solver drift, 500 steps**", (e) => evidence(e).drift],
        ],
      ),
    ),
    "",
    table(
      ["Signal for the error that **remains after the check**", ...names],
      ranking(
        (e) => audited(e).error.near,
        [
          ["Error the network expects", (e) => evidence(e).expected],
          ["Solver drift, 500 steps", (e) => evidence(e).drift],
          ["**Pace of the solver at the end of the check**", (e) => evidence(e).pace],
        ],
      ),
    ),
    "",
  );
  const wrong = everyone.cases.map((e) => e.predicted.near / evidence(e).drift);
  out.push(
    `The drift is also the right size, not just the right order: the true error is ${median(wrong).toFixed(2)} times the drift, and between ${quantile(wrong, 0.05).toFixed(2)} and ${quantile(wrong, 0.95).toFixed(2)} times in nine cases out of ten.`,
    "",
  );
  const floors = everyone.cases.map((e) => e.residual.truth / e.residual.predicted);
  out.push(
    `The finite-difference residual of the *true* solution is ${percent(median(floors), 0)} of the prediction's residual (median). That floor is why a small residual does not mean a small error.`,
    "",
  );

  out.push("### Do the promised margins hold?", "");
  out.push(`Target: ${percent(calibration.coverage, 0)}.`, "");
  const share = (cases: Evaluation[], ok: (e: Evaluation) => boolean): string =>
    percent(cases.filter(ok).length / cases.length, 0);
  out.push(
    table(
      ["Promise", ...sets.map((s) => s.name)],
      (["predicted", "audited"] as const).flatMap((stage) => {
        const judged = (e: Evaluation): Judgement => {
          const { drift, pace, ...own } = audited(e).evidence;
          return judge(calibration, stage === "audited" ? { ...own, drift, pace } : own);
        };
        const error = (e: Evaluation) => (stage === "audited" ? audited(e).error : e.predicted);
        const c = calibration.stages[stage];
        return [
          [
            `Flow error bound, ${stage}`,
            ...sets.map((s) => share(s.cases, (e) => error(e).near <= judged(e).bound)),
          ],
          [
            `Drag interval, ${stage}`,
            ...sets.map((s) => {
              const width = median(s.cases.map((e) => judged(e).dragMargin));
              return `${share(s.cases, (e) => error(e).drag <= judged(e).dragMargin)} (typically ± ${percent(width)})`;
            }),
          ],
          [
            `Doubt map bounds 90 % of cells, ${stage}`,
            ...sets.map((s) => share(s.cases, (e) => error(e).local <= c.localFactor)),
          ],
          [
            `Flagged as unfamiliar, ${stage}`,
            ...sets.map((s) => share(s.cases, (e) => judged(e).verdict === "unfamiliar")),
          ],
        ];
      }),
    ),
    "",
  );

  out.push("### Does starting from the prediction save time?", "");
  out.push(
    table(
      [
        "",
        "Steps from rest",
        "Steps from the prediction",
        "Speed-up (geometric mean)",
        "Slower than from rest",
      ],
      sets.map(({ name, cases }) => {
        const steady = cases.filter((e) => e.steady && e.warm.state === "steady");
        const gain = steady.map((e) => Math.log(e.steps.cold / e.steps.warm));
        return [
          `${name} (${steady.length} steady cases)`,
          String(median(steady.map((e) => e.steps.cold))),
          String(median(steady.map((e) => e.steps.warm))),
          `${Math.exp(gain.reduce((a, b) => a + b, 0) / gain.length).toFixed(2)}×`,
          share(steady, (e) => e.steps.warm > e.steps.cold),
        ];
      }),
    ),
    "",
  );
  return out.join("\n");
}
