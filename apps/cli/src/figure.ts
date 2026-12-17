import { spearman } from "@tunnel/trust";
import { type Evaluation, readEvaluations } from "./evaluate.ts";

const INK = "#15252c";
const SOFT = "#50626a";
const LINE = "#b9c5c6";
const SURFACE = "#f7f8f6";
const PANEL = { width: 330, height: 260, left: 62, gap: 64, top: 92 };

interface Group {
  name: string;
  color: string;
  cases: Evaluation[];
}

/** A picture of the central claim: which signal knows the true error without seeing the answer? */
export function trustFigure(test: string, unfamiliar: string): string {
  const groups: Group[] = [
    { name: "Familiar shapes", color: "#1456c8", cases: readEvaluations(test) },
    { name: "Unfamiliar shapes", color: "#a3226b", cases: readEvaluations(unfamiliar) },
  ];
  const drift = (e: Evaluation): number => {
    const audit = e.audits.find((a) => a.steps === 500);
    if (!audit) throw new Error(`${e.id} has no audit of 500 steps`);
    return 100 * audit.evidence.drift;
  };
  const panels = [
    panel("Drift in the solver, 500 steps", "Movement of the flow, % of wind speed", groups, drift),
    panel("Equation residual", "Finite-difference residual, × 1000", groups, (e) => {
      return 1000 * e.residual.predicted;
    }),
  ];
  const step = PANEL.width + PANEL.gap;
  const width = PANEL.left + 2 * PANEL.width + PANEL.gap + 24;
  const height = PANEL.top + PANEL.height + 58;
  const key = groups.map(({ name, color, cases }, i) => {
    const x = PANEL.left + 6 + i * 190;
    return `${mark(x, 47, color, i, 5)}<text x="${x + 12}" y="51">${name} (${cases.length})</text>`;
  });
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" font-family="system-ui, -apple-system, sans-serif" font-size="12.5" fill="${SOFT}" role="img" aria-label="True error of each prediction against two ways of estimating it">
<rect width="${width}" height="${height}" fill="${SURFACE}"/>
<text x="${PANEL.left}" y="27" font-size="15" font-weight="600" fill="${INK}">True error of the AI’s flow, % of wind speed, against two ways to guess it</text>
${key.join("\n")}
${panels.map((p, i) => `<g transform="translate(${PANEL.left + i * step} ${PANEL.top})">${p}</g>`).join("\n")}
</svg>
`;
}

/** Filled circles and open diamonds, so the groups differ by more than colour. */
function mark(x: number, y: number, color: string, kind: number, r: number): string {
  const [cx, cy] = [x.toFixed(1), y.toFixed(1)];
  return kind === 0
    ? `<circle cx="${cx}" cy="${cy}" r="${r}" fill="${color}" stroke="${SURFACE}" stroke-width="1"/>`
    : `<path d="M${cx} ${cy}m0 ${-r - 1}l${r + 1} ${r + 1}l${-r - 1} ${r + 1}l${-r - 1} ${-r - 1}z" fill="${SURFACE}" stroke="${color}" stroke-width="1.8"/>`;
}

function panel(
  title: string,
  label: string,
  groups: Group[],
  signal: (e: Evaluation) => number,
): string {
  const error = (e: Evaluation): number => 100 * e.predicted.near;
  const all = groups.flatMap((g) => g.cases);
  const x = logScale(all.map(signal), PANEL.width);
  const y = logScale(all.map(error), PANEL.height);
  const rank = spearman(all.map(signal), all.map(error));
  const { width, height } = PANEL;
  const grid = [
    ...y.ticks.map(
      (t) =>
        `<path d="M0 ${height - y.at(t)}H${width}" stroke="${LINE}" stroke-width="1" opacity=".6"/><text x="-8" y="${height - y.at(t) + 4}" text-anchor="end">${t}</text>`,
    ),
    ...x.ticks.map(
      (t) =>
        `<path d="M${x.at(t)} 0V${height}" stroke="${LINE}" stroke-width="1" opacity=".6"/><text x="${x.at(t)}" y="${height + 18}" text-anchor="middle">${t}</text>`,
    ),
  ];
  const marks = groups.flatMap(({ cases, color }, kind) =>
    cases.map((e) => mark(x.at(signal(e)), height - y.at(error(e)), color, kind, 3.5)),
  );
  return `<text y="-12" font-size="13.5" font-weight="600" fill="${INK}">${title}</text>
<text x="${width}" y="-12" text-anchor="end">rank correlation ${rank.toFixed(2)}</text>
${grid.join("")}
${marks.join("")}
<text x="${width / 2}" y="${height + 40}" text-anchor="middle">${label}</text>`;
}

function logScale(values: number[], size: number): { at(v: number): number; ticks: number[] } {
  const [low, high] = [Math.min(...values) / 1.1, Math.max(...values) * 1.1];
  const at = (v: number): number => (size * Math.log(v / low)) / Math.log(high / low);
  const ticks: number[] = [];
  for (let decade = -4; decade <= 4; decade++) {
    for (const step of [1, 2, 5]) {
      const tick = Number((step * 10 ** decade).toPrecision(1));
      if (tick >= low && tick <= high) ticks.push(tick);
    }
  }
  return { at: (v) => Number(at(v).toFixed(1)), ticks };
}
