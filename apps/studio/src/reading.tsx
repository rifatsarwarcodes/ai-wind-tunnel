import type { Estimate } from "@tunnel/engine";
import type { Judgement } from "@tunnel/trust";
import type { Session, State } from "./session.ts";

const signed = (v: number): string => (Math.abs(v) < 0.005 ? "0.00" : v.toFixed(2));
const percent = (v: number): string => {
  const p = v * 100;
  return `${p < 10 ? p.toFixed(1) : Math.round(p)}%`;
};

function explain(judgement: Judgement): string {
  const limit = percent(judgement.bound);
  if (judgement.verdict === "unfamiliar") {
    return "This is unlike anything the AI was tested on, so its error margins don’t hold here. Run the full simulation before relying on it.";
  }
  if (judgement.verdict === "doubtful") {
    return `The AI is less sure than usual. The flow could be off by up to ${limit}. Amber threads show where.`;
  }
  return `In nine cases out of ten like this, the flow is off by less than ${limit}.`;
}

/** Once something better is known, the first guess is compared with it instead of hedged. */
function miss(guess: number, better: number): string {
  const off = guess / better - 1;
  if (Math.abs(off) < 0.005) return "by the AI, spot on";
  return `by the AI, ${percent(Math.abs(off))} too ${off < 0 ? "low" : "high"}`;
}

interface Row {
  name: string;
  how: string;
  drag?: string;
  active: boolean;
}

/**
 * Only a checked flow gets a margin. Margins for bare predictions hold for shapes like those in the
 * training data, but on unfamiliar ones they held in fewer than one case in four (docs/research.md).
 */
function checkedDrag(estimate?: Estimate): string | undefined {
  if (!estimate) return undefined;
  const { coefficients, judgement } = estimate;
  const drag = coefficients[0].toFixed(2);
  if (!judgement || judgement.verdict === "unfamiliar") return drag;
  // Rounded up: a margin must never look smaller than it is.
  const width = Math.ceil(100 * coefficients[0] * judgement.dragMargin) / 100;
  return `${drag} ± ${width.toFixed(2)}`;
}

function rows({ stage, predicted, checked, solve }: State): Row[] {
  const better = (solve ?? checked)?.coefficients[0];
  return [
    {
      name: "Predicted",
      how: predicted && better ? miss(predicted.coefficients[0], better) : "by the AI",
      drag: predicted?.coefficients[0].toFixed(2),
      active: stage === "predicted",
    },
    {
      name: "Checked",
      how: "by a short simulation",
      drag: checkedDrag(checked),
      active: stage === "checked",
    },
    {
      name: "Solved",
      how: "by the full simulation",
      drag: solve?.coefficients[0].toFixed(2),
      active: stage === "solving" || stage === "solved",
    },
  ];
}

export function Reading({ session, state }: { session: Session; state: State }) {
  const { stage, predicted, checked, solve } = state;
  const newest = checked ?? predicted;
  const coefficients = solve?.coefficients ?? newest?.coefficients;
  const verdict = stage === "solved" ? "solved" : checked?.judgement?.verdict;

  return (
    <section className="reading" aria-label="Results" data-verdict={verdict}>
      <dl>
        <div className="drag">
          <dt>Drag coefficient</dt>
          <dd>{coefficients ? coefficients[0].toFixed(2) : "–"}</dd>
        </div>
        <div>
          <dt>Lift</dt>
          <dd>{coefficients ? signed(coefficients[2]) : "–"}</dd>
        </div>
        <div>
          <dt>Side</dt>
          <dd>{coefficients ? signed(coefficients[1]) : "–"}</dd>
        </div>
      </dl>
      <div className="certainty">
        <ol>
          {rows(state).map((row) => (
            <li key={row.name} data-active={row.active} data-done={row.drag !== undefined}>
              <b>{row.name}</b> <span>{row.how}</span>
              <output>{row.drag ?? "–"}</output>
            </li>
          ))}
        </ol>
        <p aria-live="polite">{summary(state)}</p>
        {stage === "solving" ? (
          <button type="button" onClick={() => session.stopSolving()}>
            Stop after {solve?.steps.toLocaleString("en") ?? "0"} steps
          </button>
        ) : (
          <button
            type="button"
            className="primary"
            disabled={stage !== "checked"}
            onClick={() => session.solve()}
          >
            {stage === "solved" ? "Fully simulated" : "Run the full simulation"}
          </button>
        )}
      </div>
    </section>
  );
}

function summary({ stage, predicted, checked, solve }: State): string {
  if (stage === "solved" && solve && predicted) {
    const truth = solve.coefficients[0];
    const miss = percent(Math.abs(predicted.coefficients[0] - truth) / Math.abs(truth));
    const wave =
      solve.state === "unsteady" ? " This wake never settles, so it shows the average." : "";
    return `Settled after ${solve.steps.toLocaleString("en")} steps. The AI’s first guess for drag was ${miss} off.${wave}`;
  }
  if (stage === "solving") return "The simulation is taking over from the prediction.";
  return checked?.judgement
    ? explain(checked.judgement)
    : "A first guess by the AI. The check starts when the controls rest.";
}
