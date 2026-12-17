import { type Estimate, type VerifyProgress, WindTunnel } from "@tunnel/engine";
import {
  bakeBody,
  eulerToMatrix,
  type FittedMesh,
  GALLERY,
  type Orientation,
} from "@tunnel/geometry";
import { type Gpu, requestGpu } from "@tunnel/gpu";
import { TUNNEL } from "@tunnel/solver";
import type { Calibration } from "@tunnel/trust";
import { type Camera, pickSphere, type SliceField, TunnelView } from "@tunnel/view";
import { GeometryClient } from "./geometry-client.ts";
import { vtkImage } from "./vtk.ts";

export type Stage = "predicted" | "checked" | "solving" | "solved";

export interface SweepPoint {
  pitch: number;
  drag: number;
  lift: number;
}

export interface State {
  phase: "starting" | "ready" | "failed";
  /** Shown instead of the tunnel when `phase` is failed, above the controls otherwise. */
  problem?: string;
  shape: { id: string; name: string; uploaded: boolean };
  loading: boolean;
  orientation: Orientation;
  reynolds: number;
  stage: Stage;
  predicted?: Estimate;
  checked?: Estimate;
  solve?: VerifyProgress;
  /** Predictions across pitch angles for the current shape, yaw, roll and speed. */
  sweep: SweepPoint[];
  /** Full simulations finished at other pitch angles of the same sweep. */
  solvedPoints: SweepPoint[];
  pressure: boolean;
  slice: SliceField;
}

const LEVEL: Orientation = { pitch: 0, yaw: 0, roll: 0 };
export const LIMITS = { pitch: 45, yaw: 90, roll: 90, reynolds: [20, 300] } as const;
const SWEEP = Array.from({ length: 19 }, (_, i) => -LIMITS.pitch + i * 5);
/** Quiet time after the last change before the slower, more careful steps begin. */
const PAUSE = 260;
const HOME: Camera = { target: [57, 32, 29], distance: 152, azimuth: -2.0, elevation: 0.33 };

const clamp = (v: number, lo: number, hi: number): number => Math.min(hi, Math.max(lo, v));

/**
 * Everything behind the interface: owns the GPU, decides what to compute next, draws every frame.
 *
 * Work runs strictly one job at a time. Any change to the shape, attitude or speed raises
 * `revision`; jobs compare it after each step and quietly stop once they are out of date.
 */
export class Session {
  private state: State = {
    phase: "starting",
    shape: { id: GALLERY[0].id, name: GALLERY[0].name, uploaded: false },
    loading: true,
    orientation: LEVEL,
    reynolds: 150,
    stage: "predicted",
    sweep: [],
    solvedPoints: [],
    pressure: true,
    slice: "none",
  };
  private readonly listeners = new Set<() => void>();
  private readonly geometry = new GeometryClient();
  private readonly canvas: HTMLCanvasElement;
  private readonly calm = matchMedia("(prefers-reduced-motion: reduce)");
  private gpu?: Gpu;
  private tunnel?: WindTunnel;
  private view?: TunnelView;
  private calibration?: Calibration;
  private fitted?: FittedMesh;
  private bodies = 0;
  private radius = 24;
  private camera: Camera = HOME;
  private revision = 0;
  private handled = -1;
  /** Identifies everything a sweep depends on; pitch alone does not invalidate it. */
  private sweepKey = "";
  private working = false;
  private solveRequested = false;
  private abort?: AbortController;
  private frame = 0;
  private closed = false;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    this.start().catch((error) => this.fail(error));
  }

  readonly subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  };
  readonly snapshot = (): State => this.state;

  async chooseGallery(id: string): Promise<void> {
    const item = GALLERY.find((g) => g.id === id);
    if (!item) return;
    await this.load({ id, name: item.name, uploaded: false }, () =>
      this.geometry.prepare({ kind: "gallery", shape: id }),
    );
  }

  async openFile(file: File): Promise<void> {
    const name = file.name.replace(/\.[^.]+$/, "");
    await this.load({ id: `file:${file.name}`, name, uploaded: true }, async () =>
      this.geometry.prepare({ kind: "file", data: await file.arrayBuffer() }),
    );
  }

  /** Quarter turns for uploads whose axes differ from the tunnel's. */
  async turnModel(axis: "x" | "z"): Promise<void> {
    const mesh = this.fitted?.full;
    if (!mesh) return;
    await this.load(this.state.shape, () => this.geometry.prepare({ kind: "turn", mesh, axis }));
  }

  setOrientation(change: Partial<Orientation>): void {
    const o = { ...this.state.orientation, ...change };
    const within = (v: number, limit: number): number => Math.round(clamp(v, -limit, limit));
    this.change({
      orientation: {
        pitch: within(o.pitch, LIMITS.pitch),
        yaw: within(o.yaw, LIMITS.yaw),
        roll: within(o.roll, LIMITS.roll),
      },
    });
  }

  setReynolds(reynolds: number): void {
    this.change({ reynolds: clamp(reynolds, ...LIMITS.reynolds) });
  }

  show(change: Partial<Pick<State, "pressure" | "slice">>): void {
    this.update(change);
  }

  /** The displayed flow as a VTK image file, which ParaView and similar tools open directly. */
  async exportFlow(): Promise<Blob | undefined> {
    if (!this.gpu || !this.tunnel) return undefined;
    const [flow, sdf, doubt] = await Promise.all(
      [this.tunnel.flow, this.tunnel.sdf, this.tunnel.doubt].map((b) => this.gpu?.readF32(b)),
    );
    return flow && sdf && doubt && vtkImage(TUNNEL, { flow, sdf, doubt });
  }

  /** The current set-up as a link fragment. Uploaded files stay on this computer, so have none. */
  link(): string | undefined {
    const { shape, orientation: o, reynolds } = this.state;
    if (shape.uploaded) return undefined;
    return `#${[shape.id, o.pitch, o.yaw, o.roll, Math.round(reynolds)].join("/")}`;
  }

  solve(): void {
    this.solveRequested = true;
    this.update({ stage: "solving", solve: undefined });
    void this.work();
  }

  stopSolving(): void {
    this.abort?.abort();
  }

  /** True when the pointer is over the model, so dragging should turn it and not the camera. */
  overModel(x: number, y: number): boolean {
    if (!this.view) return false;
    const box = this.canvas.getBoundingClientRect();
    const nx = ((x - box.left) / box.width) * 2 - 1;
    const ny = 1 - ((y - box.top) / box.height) * 2;
    return pickSphere(this.view.viewport(this.camera), nx, ny, TUNNEL.center, this.radius * 0.8);
  }

  look(dx: number, dy: number): void {
    this.camera = {
      ...this.camera,
      azimuth: this.camera.azimuth - dx * 0.006,
      elevation: clamp(this.camera.elevation + dy * 0.006, -0.25, 1.45),
    };
  }

  zoom(amount: number): void {
    const distance = clamp(this.camera.distance * Math.exp(amount), 70, 320);
    this.camera = { ...this.camera, distance };
  }

  close(): void {
    this.closed = true;
    this.revision += 1;
    this.abort?.abort();
    cancelAnimationFrame(this.frame);
    this.geometry.destroy();
    this.view?.destroy();
    this.tunnel?.destroy();
    this.gpu?.destroy();
  }

  private restore(): string {
    const [id, ...numbers] = location.hash.slice(1).split("/");
    const item = GALLERY.find((g) => g.id === id);
    const [pitch, yaw, roll, reynolds] = numbers.map(Number);
    if (!item || numbers.length !== 4 || ![pitch, yaw, roll, reynolds].every(Number.isFinite)) {
      return GALLERY[0].id;
    }
    this.state = { ...this.state, shape: { id, name: item.name, uploaded: false } };
    this.setOrientation({ pitch, yaw, roll });
    this.setReynolds(reynolds);
    return id;
  }

  private async start(): Promise<void> {
    if (!navigator.gpu) {
      throw new Error(
        "This browser has no WebGPU, which the simulation runs on. Use a current version of Chrome, Edge, Safari or Firefox.",
      );
    }
    const fetchOk = async (path: string): Promise<Response> => {
      const response = await fetch(path);
      if (!response.ok) throw new Error(`Could not load ${path} (${response.status})`);
      return response;
    };
    const [gpu, model, calibration] = await Promise.all([
      requestGpu(navigator.gpu),
      fetchOk("./model/surrogate.safetensors").then((r) => r.arrayBuffer()),
      fetchOk("./model/calibration.json").then((r) => r.json() as Promise<Calibration>),
    ]);
    if (this.closed) return gpu.destroy();
    this.gpu = gpu;
    this.calibration = calibration;
    gpu.lost.then((why) => this.fail(new Error(`The graphics device stopped responding. ${why}`)));
    this.tunnel = await WindTunnel.create(gpu, model, calibration);
    this.view = await TunnelView.create(gpu, this.canvas, TUNNEL, this.tunnel);
    this.update({ phase: "ready" });
    await this.chooseGallery(this.restore());
    this.draw(performance.now());
  }

  private async load(shape: State["shape"], prepare: () => Promise<FittedMesh>): Promise<void> {
    this.abort?.abort();
    this.revision += 1;
    const revision = this.revision;
    this.update({ loading: true, problem: undefined });
    try {
      const fitted = await prepare();
      if (revision !== this.revision || !this.gpu) return;
      const body = await bakeBody(this.gpu, fitted);
      await this.settled();
      if (revision !== this.revision || !this.tunnel || !this.view) return;
      this.tunnel.setBody(body);
      this.bodies += 1;
      this.radius = body.radius * this.tunnel.scale;
      this.fitted = fitted;
      this.view.setMesh(body.mesh.positions, body.mesh.indices);
      const turned = shape.id === this.state.shape.id;
      this.change({ shape, loading: false, ...(turned ? {} : { orientation: LEVEL }) });
      if (body.shell) {
        this.update({ problem: "This model has no inside, so it was given a thin wall." });
      }
    } catch (error) {
      if (revision !== this.revision) return;
      const message = error instanceof Error ? error.message : String(error);
      this.update({ loading: false, problem: message });
      this.revision += 1;
      void this.work();
    }
  }

  private change(change: Partial<State>): void {
    this.abort?.abort();
    this.solveRequested = false;
    this.revision += 1;
    this.update({ ...change, stage: "predicted", checked: undefined, solve: undefined });
    void this.work();
  }

  /** Waits for the current job to notice it is out of date. */
  private async settled(): Promise<void> {
    while (this.working) await new Promise((resolve) => setTimeout(resolve, 8));
  }

  private async work(): Promise<void> {
    if (this.working || !this.tunnel || this.state.loading) return;
    this.working = true;
    try {
      while (!this.closed && !this.state.loading) {
        if (this.handled !== this.revision) await this.respond(this.tunnel);
        else if (this.solveRequested) await this.runSolver(this.tunnel);
        else break;
      }
    } catch (error) {
      this.fail(error);
    } finally {
      this.working = false;
    }
  }

  /** One quick look at once, then the careful version when the controls have come to rest. */
  private async respond(tunnel: WindTunnel): Promise<void> {
    const revision = this.revision;
    const stale = (): boolean => revision !== this.revision || this.closed;
    await tunnel.setPose({
      rotation: eulerToMatrix(this.state.orientation),
      reynolds: this.state.reynolds,
    });
    this.update({ predicted: await tunnel.predict("quick") });
    await new Promise((resolve) => setTimeout(resolve, stale() ? 0 : PAUSE));
    if (stale()) return;
    await this.runSweep(tunnel, stale);
    if (stale()) return;
    const predicted = await tunnel.predict("careful");
    if (stale()) return;
    this.update({ predicted });
    const checked = await tunnel.audit();
    if (stale()) return;
    this.handled = revision;
    this.update({ checked, stage: this.solveRequested ? "solving" : "checked" });
  }

  /** Asks the network about a whole range of pitch angles, then returns to the current one. */
  private async runSweep(tunnel: WindTunnel, stale: () => boolean): Promise<void> {
    const { orientation, reynolds, shape } = this.state;
    const key = [shape.id, this.bodies, orientation.yaw, orientation.roll, reynolds].join();
    if (key === this.sweepKey) return;
    this.sweepKey = "";
    this.update({ sweep: [], solvedPoints: [] });
    const poses = SWEEP.map((pitch) => ({
      rotation: eulerToMatrix({ ...orientation, pitch }),
      reynolds,
    }));
    const sweep: SweepPoint[] = [];
    for await (const [drag, , lift] of tunnel.sweep(poses)) {
      sweep.push({ pitch: SWEEP[sweep.length], drag, lift });
      if (stale()) return;
    }
    this.sweepKey = key;
    this.update({ sweep });
    await tunnel.setPose({ rotation: eulerToMatrix(orientation), reynolds });
  }

  private async runSolver(tunnel: WindTunnel): Promise<void> {
    this.solveRequested = false;
    const abort = new AbortController();
    this.abort = abort;
    let finished = false;
    for await (const solve of tunnel.verify(abort.signal)) {
      finished = solve.state === "steady" || solve.state === "unsteady";
      if (!abort.signal.aborted) this.update({ solve, stage: finished ? "solved" : "solving" });
    }
    const { solve, orientation, solvedPoints } = this.state;
    if (finished && solve && this.handled === this.revision) {
      const [drag, , lift] = solve.coefficients;
      const others = solvedPoints.filter((p) => p.pitch !== orientation.pitch);
      this.update({ solvedPoints: [...others, { pitch: orientation.pitch, drag, lift }] });
    }
    if (!finished && this.handled === this.revision) {
      this.update({ stage: "checked", solve: undefined });
    }
  }

  private readonly draw = (now: number): void => {
    if (this.closed || this.state.phase !== "ready") return;
    this.frame = requestAnimationFrame(this.draw);
    const ratio = Math.min(2, devicePixelRatio);
    const width = Math.round(this.canvas.clientWidth * ratio);
    const height = Math.round(this.canvas.clientHeight * ratio);
    if (this.canvas.width !== width || this.canvas.height !== height) {
      this.canvas.width = width;
      this.canvas.height = height;
    }
    const { stage, pressure, slice, orientation, checked } = this.state;
    const stages = this.calibration?.stages;
    const doubtScale = checked ? stages?.audited.localFactor : stages?.predicted.localFactor;
    this.view?.render(
      {
        camera: this.camera,
        center: TUNNEL.center,
        scale: this.tunnel?.scale ?? 1,
        radius: this.radius,
        rotation: eulerToMatrix(orientation),
        doubtScale: stage === "solved" ? 0 : (doubtScale ?? 1),
        pressure,
        slice,
        still: this.calm.matches,
      },
      now / 1000,
      ratio,
    );
  };

  private fail(error: unknown): void {
    if (this.closed) return;
    console.error(error);
    this.update({
      phase: "failed",
      loading: false,
      problem: error instanceof Error ? error.message : String(error),
    });
  }

  private update(change: Partial<State>): void {
    this.state = { ...this.state, ...change };
    for (const listener of this.listeners) listener();
  }
}
