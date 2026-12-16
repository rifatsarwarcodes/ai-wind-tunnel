import type { SliceField } from "@tunnel/view";
import { LIMITS, type Session, type State } from "./session.ts";

const SLICES: { id: SliceField; name: string }[] = [
  { id: "none", name: "Off" },
  { id: "speed", name: "Speed" },
  { id: "pressure", name: "Pressure" },
  { id: "doubt", name: "Doubt" },
];

/** What the Reynolds number means for something you could hold: a 2 cm model in ordinary air. */
function everyday(reynolds: number): string {
  const metresPerSecond = (reynolds * 1.5e-5) / 0.02;
  return `Reynolds ${Math.round(reynolds)}, like a 2 cm model in a ${Math.round(metresPerSecond * 100)} cm/s draught`;
}

export function Controls({ session, state }: { session: Session; state: State }) {
  const { orientation, reynolds } = state;
  const [slowest, fastest] = LIMITS.reynolds;
  const ratio = Math.log(fastest / slowest);
  return (
    <section className="controls" aria-label="Tunnel controls">
      <Slider
        name="Air speed"
        value={Math.log(reynolds / slowest) / ratio}
        min={0}
        max={1}
        step={0.01}
        reading={everyday(reynolds)}
        onChange={(v) => session.setReynolds(slowest * Math.exp(v * ratio))}
      />
      <div className="angles">
        {(["pitch", "yaw", "roll"] as const).map((axis) => (
          <Slider
            key={axis}
            name={axis === "pitch" ? "Pitch" : axis === "yaw" ? "Yaw" : "Roll"}
            value={orientation[axis]}
            min={-LIMITS[axis]}
            max={LIMITS[axis]}
            step={1}
            reading={`${orientation[axis]}°`}
            onChange={(v) => session.setOrientation({ [axis]: v })}
          />
        ))}
      </div>
      <div className="options">
        <fieldset>
          <legend>Cut through the air</legend>
          {SLICES.map(({ id, name }) => (
            <label key={id}>
              <input
                type="radio"
                name="slice"
                checked={state.slice === id}
                onChange={() => session.show({ slice: id })}
              />
              <span>{name}</span>
            </label>
          ))}
        </fieldset>
        <label className="toggle">
          <input
            type="checkbox"
            checked={state.pressure}
            onChange={(e) => session.show({ pressure: e.target.checked })}
          />
          <span>Pressure on the model</span>
        </label>
        {state.shape.uploaded && (
          <div className="turns">
            <button type="button" onClick={() => void session.turnModel("x")}>
              Tip over
            </button>
            <button type="button" onClick={() => void session.turnModel("z")}>
              Turn nose
            </button>
          </div>
        )}
      </div>
    </section>
  );
}

function Slider(props: {
  name: string;
  value: number;
  min: number;
  max: number;
  step: number;
  reading: string;
  onChange(value: number): void;
}) {
  const { name, reading, onChange, ...range } = props;
  return (
    <label className="slider">
      <span className="name">{name}</span>
      <span className="value">{reading}</span>
      <input
        type="range"
        {...range}
        aria-valuetext={reading}
        onChange={(e) => onChange(Number(e.target.value))}
      />
    </label>
  );
}
