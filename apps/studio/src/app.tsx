import { type DragEvent, useEffect, useRef, useState, useSyncExternalStore } from "react";
import { Controls } from "./controls.tsx";
import { Reading } from "./reading.tsx";
import { Session } from "./session.ts";
import { Shapes } from "./shapes.tsx";
import { Share } from "./share.tsx";
import { Sweep } from "./sweep.tsx";

export function App() {
  const canvas = useRef<HTMLCanvasElement>(null);
  const [session, setSession] = useState<Session>();

  useEffect(() => {
    if (!canvas.current) return;
    const created = new Session(canvas.current);
    setSession(created);
    return () => created.close();
  }, []);

  return (
    <main className="studio">
      <canvas ref={canvas} className="tunnel" aria-label="Airflow around the model, in 3D" />
      {session && <Interface session={session} canvas={canvas.current} />}
    </main>
  );
}

function Interface({ session, canvas }: { session: Session; canvas: HTMLCanvasElement | null }) {
  const state = useSyncExternalStore(session.subscribe, session.snapshot);
  const [dropping, setDropping] = useState(false);
  usePointer(session, canvas);

  if (state.phase === "failed") {
    return (
      <div className="halt" role="alert">
        <h1>The tunnel can’t run</h1>
        <p>{state.problem}</p>
        <button type="button" className="primary" onClick={() => location.reload()}>
          Try again
        </button>
      </div>
    );
  }

  const drop = (event: DragEvent): void => {
    event.preventDefault();
    setDropping(false);
    const file = event.dataTransfer.files[0];
    if (file) void session.openFile(file);
  };

  return (
    // biome-ignore lint/a11y/noStaticElementInteractions: dropping a file has a button equivalent.
    <div
      className="interface"
      data-dropping={dropping}
      onDragOver={(e) => {
        e.preventDefault();
        setDropping(true);
      }}
      onDragLeave={(e) => e.currentTarget === e.target && setDropping(false)}
      onDrop={drop}
    >
      <header>
        <h1>AI Wind Tunnel</h1>
        <Shapes session={session} state={state} />
        <Share session={session} state={state} />
      </header>
      <p className="status" role="status">
        {state.phase === "starting"
          ? "Loading the model"
          : state.loading
            ? `Preparing ${state.shape.name.toLowerCase()}`
            : (state.problem ?? "")}
      </p>
      <footer>
        <Controls session={session} state={state} />
        <Sweep session={session} state={state} />
        <Reading session={session} state={state} />
      </footer>
      {dropping && <div className="dropzone">Drop the file to put it in the tunnel</div>}
    </div>
  );
}

/** Dragging the model turns it, dragging the air moves the camera, wheel or pinch zooms. */
function usePointer(session: Session, canvas: HTMLCanvasElement | null): void {
  useEffect(() => {
    if (!canvas) return;
    const fingers = new Map<number, { x: number; y: number }>();
    let turning = false;
    let start = { pitch: 0, yaw: 0, x: 0, y: 0 };
    const gap = (): number => {
      const [a, b] = [...fingers.values()];
      return Math.hypot(a.x - b.x, a.y - b.y);
    };
    const down = (e: PointerEvent): void => {
      canvas.setPointerCapture(e.pointerId);
      fingers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      turning = fingers.size === 1 && session.overModel(e.clientX, e.clientY);
      start = { ...session.snapshot().orientation, x: e.clientX, y: e.clientY };
    };
    const move = (e: PointerEvent): void => {
      const last = fingers.get(e.pointerId);
      if (!last) {
        canvas.dataset.over = session.overModel(e.clientX, e.clientY) ? "model" : "air";
        return;
      }
      const before = fingers.size === 2 ? gap() : 0;
      fingers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      if (fingers.size === 2) session.zoom(Math.log(before / Math.max(1, gap())));
      else if (turning) {
        session.setOrientation({
          yaw: start.yaw + (e.clientX - start.x) * 0.35,
          pitch: start.pitch - (e.clientY - start.y) * 0.25,
        });
      } else session.look(e.clientX - last.x, e.clientY - last.y);
    };
    const up = (e: PointerEvent): void => {
      fingers.delete(e.pointerId);
    };
    const wheel = (e: WheelEvent): void => {
      e.preventDefault();
      session.zoom(e.deltaY * 0.0015);
    };
    const abort = new AbortController();
    const options = { signal: abort.signal };
    canvas.addEventListener("pointerdown", down, options);
    canvas.addEventListener("pointermove", move, options);
    canvas.addEventListener("pointerup", up, options);
    canvas.addEventListener("pointercancel", up, options);
    canvas.addEventListener("wheel", wheel, { ...options, passive: false });
    return () => abort.abort();
  }, [session, canvas]);
}
