import { type PointerEvent, useState } from "react";
import type { Session, State, SweepPoint } from "./session.ts";

const [WIDTH, HEIGHT] = [320, 148];
const MARGIN = { left: 24, right: 34, top: 10, bottom: 20 };
const [FIRST, LAST] = [-30, 30];
const SERIES = [
  { key: "drag", name: "Drag" },
  { key: "lift", name: "Lift" },
] as const;

const x = (pitch: number): number =>
  MARGIN.left + ((pitch - FIRST) / (LAST - FIRST)) * (WIDTH - MARGIN.left - MARGIN.right);

/** Smallest round step that gives at most five gridlines. */
function ticks(low: number, high: number): number[] {
  const step = [0.5, 1, 2, 5, 10].find((s) => (high - low) / s <= 5) ?? 20;
  const first = Math.floor(low / step);
  const count = Math.ceil(high / step) - first;
  return Array.from({ length: count + 1 }, (_, i) => (first + i) * step);
}

/** The value between sweep points, for the current angle and the tooltip. */
function at(points: readonly SweepPoint[], pitch: number, key: "drag" | "lift"): number {
  const i = Math.max(
    1,
    points.findIndex((p) => p.pitch >= pitch),
  );
  const [a, b] = [points[i - 1], points[i]];
  return a[key] + ((pitch - a.pitch) / (b.pitch - a.pitch)) * (b[key] - a[key]);
}

/** Lift and drag over pitch. Lines are the AI, dots are finished simulations. */
export function Sweep({ session, state }: { session: Session; state: State }) {
  const { sweep, solvedPoints, orientation } = state;
  const [hover, setHover] = useState<number>();
  const ready = sweep.length > 1;
  const values = [...sweep, ...solvedPoints].flatMap((p) => [p.drag, p.lift]);
  const scale = ticks(Math.min(0, ...values), Math.max(1, ...values));
  const [low, high] = [scale[0], scale[scale.length - 1]];
  const y = (v: number): number =>
    MARGIN.top + ((high - v) / (high - low)) * (HEIGHT - MARGIN.top - MARGIN.bottom);

  const pitchAt = (e: PointerEvent<SVGSVGElement>): number => {
    const box = e.currentTarget.getBoundingClientRect();
    const px = ((e.clientX - box.left) / box.width) * WIDTH;
    const t = (px - MARGIN.left) / (WIDTH - MARGIN.left - MARGIN.right);
    return Math.round(Math.min(LAST, Math.max(FIRST, FIRST + t * (LAST - FIRST))));
  };
  const shown = hover ?? Math.min(LAST, Math.max(FIRST, orientation.pitch));
  // Keep the two end labels apart when the lines finish close together.
  const ends = ready ? SERIES.map(({ key }) => y(sweep[sweep.length - 1][key])) : [0, 0];
  const crowd = Math.max(0, 13 - Math.abs(ends[0] - ends[1])) / 2;
  const nudge = ends[0] <= ends[1] ? [-crowd, crowd] : [crowd, -crowd];

  return (
    <section className="sweep" aria-label="Lift and drag over pitch">
      <p>
        <span>{ready ? `At ${shown}° pitch` : "Predicting other angles"}</span>
        {ready &&
          SERIES.map(({ key, name }) => (
            <span key={key} className={key}>
              <i /> {name} <b>{at(sweep, shown, key).toFixed(2)}</b>
            </span>
          ))}
      </p>
      {/* biome-ignore lint/a11y/useKeyWithClickEvents: the pitch slider does the same from the keyboard. */}
      <svg
        viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
        role="img"
        aria-label="Predicted lift and drag coefficients for pitch from −30 to 30 degrees"
        onPointerMove={(e) => setHover(pitchAt(e))}
        onPointerLeave={() => setHover(undefined)}
        onClick={(e) =>
          session.setOrientation({ pitch: pitchAt(e as PointerEvent<SVGSVGElement>) })
        }
      >
        {scale.map((v) => (
          <g key={v}>
            <line
              className={v === 0 ? "zero" : "grid"}
              x1={MARGIN.left}
              x2={WIDTH - MARGIN.right}
              y1={y(v)}
              y2={y(v)}
            />
            <text x={MARGIN.left - 6} y={y(v) + 3.5} textAnchor="end">
              {v}
            </text>
          </g>
        ))}
        {[-30, -15, 0, 15, 30].map((p) => (
          <text key={p} x={x(p)} y={HEIGHT - 5} textAnchor="middle">
            {p}°
          </text>
        ))}
        {ready && (
          <>
            <line
              className="cursor"
              x1={x(shown)}
              x2={x(shown)}
              y1={MARGIN.top}
              y2={HEIGHT - MARGIN.bottom}
            />
            {SERIES.map(({ key, name }, i) => (
              <g key={key} className={key}>
                <polyline points={sweep.map((p) => `${x(p.pitch)},${y(p[key])}`).join(" ")} />
                <text x={WIDTH - MARGIN.right + 5} y={ends[i] + 3.5 + nudge[i]}>
                  {name}
                </text>
                {solvedPoints
                  .filter((p) => p.pitch >= FIRST && p.pitch <= LAST)
                  .map((p) => (
                    <circle key={p.pitch} cx={x(p.pitch)} cy={y(p[key])} r={4} />
                  ))}
              </g>
            ))}
          </>
        )}
      </svg>
      <p className="key">
        Lines are the AI.{" "}
        {solvedPoints.length > 0 ? "Dots are full simulations." : "Click to set the pitch."}
      </p>
    </section>
  );
}
