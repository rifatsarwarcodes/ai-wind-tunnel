import type { FittedMesh } from "@tunnel/geometry";
import type { GeometryReply, GeometryRequest } from "./geometry.worker.ts";

type Job = GeometryRequest extends infer R
  ? R extends { id: number }
    ? Omit<R, "id">
    : never
  : never;

/** Prepares shapes off the main thread. */
export class GeometryClient {
  private readonly worker = new Worker(new URL("./geometry.worker.ts", import.meta.url), {
    type: "module",
  });
  private readonly waiting = new Map<number, (reply: GeometryReply) => void>();
  private next = 0;

  constructor() {
    this.worker.onmessage = ({ data }: MessageEvent<GeometryReply>) => {
      this.waiting.get(data.id)?.(data);
      this.waiting.delete(data.id);
    };
  }

  prepare(job: Job): Promise<FittedMesh> {
    const id = this.next++;
    return new Promise((resolve, reject) => {
      this.waiting.set(id, (reply) =>
        "error" in reply ? reject(new Error(reply.error)) : resolve(reply.fitted),
      );
      this.worker.postMessage({ ...job, id });
    });
  }

  destroy(): void {
    this.worker.terminate();
  }
}
