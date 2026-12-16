import { writeFileSync } from "node:fs";
import {
  auroc,
  type Calibration,
  type CalibrationCase,
  calibrate,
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
    "Rank correlation between each signal and the true flow error of the prediction, and the probability that the signal ranks one of the worst 10 % of cases above an ordinary one.",
    "",
  );
  const everyone = { name: "both together", cases: sets.flatMap((s) => s.cases) };
  const signals: [string, (e: Evaluation) => number][] = [
    ["Equation residual by finite differences (usual approach)", (e) => e.residual.predicted],
    ["Error the network expects", (e) => audited(e).evidence.expected],
    ["Disagreement between symmetric views", (e) => audited(e).evidence.disagreement],
    ["Solver drift, 250 steps", (e) => audited(e, 250).evidence.drift],
    ["**Solver drift, 500 steps**", (e) => audited(e).evidence.drift],
  ];
  const groups = [...sets, everyone];
  out.push(
    table(
      ["Signal", ...groups.flatMap((g) => [`Rank correlation, ${g.name}`, "Finds worst 10 %"])],
      signals.map(([label, signal]) => [
        label,
        ...groups.flatMap(({ cases }) => {
          const truth = cases.map((e) => e.predicted.near);
          const limit = quantile(truth, 0.9);
          const score = cases.map(signal);
          return [
            spearman(score, truth).toFixed(2),
            auroc(
              score,
              truth.map((t) => t > limit),
            ).toFixed(2),
          ];
        }),
      ]),
    ),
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
        const evidence = (e: Evaluation) => {
          const { drift, ...own } = audited(e).evidence;
          return stage === "audited" ? { ...own, drift } : own;
        };
        const error = (e: Evaluation) => (stage === "audited" ? audited(e).error : e.predicted);
        const c = calibration.stages[stage];
        return [
          [
            `Flow error bound, ${stage}`,
            ...sets.map((s) =>
              share(s.cases, (e) => error(e).near <= judge(calibration, evidence(e)).bound),
            ),
          ],
          [
            `Drag interval (± ${percent(c.dragMargin)}), ${stage}`,
            ...sets.map((s) => share(s.cases, (e) => error(e).drag <= c.dragMargin)),
          ],
          [
            `Doubt map bounds 90 % of cells, ${stage}`,
            ...sets.map((s) => share(s.cases, (e) => error(e).local <= c.localFactor)),
          ],
          [
            `Flagged as unfamiliar, ${stage}`,
            ...sets.map((s) =>
              share(s.cases, (e) => judge(calibration, evidence(e)).verdict === "unfamiliar"),
            ),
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
