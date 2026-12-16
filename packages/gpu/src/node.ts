import { create, globals } from "webgpu";
import { type Gpu, requestGpu } from "./gpu.ts";

Object.assign(globalThis, globals);

let dawn: GPU | undefined;

/** Opens a headless device through Dawn, the same WebGPU implementation Chrome ships. */
export function openGpu(options?: { half?: boolean }): Promise<Gpu> {
  // Dawn tears the device down if its entry point is garbage collected, so keep it reachable.
  dawn ??= create([]);
  return requestGpu(dawn, options);
}
