import { readFileSync, renameSync, writeFileSync } from "node:fs";
import { constants, zstdCompressSync, zstdDecompressSync } from "node:zlib";

/**
 * `.flow` files hold one solved case: distance field, velocity and pressure.
 *
 * Values are quantised to 16 bits, differenced along the stream and compressed, about six times
 * smaller than half floats. Layout: "FLOW", u32 header length, JSON header, zstd payload.
 */
export interface FlowHeader {
  id: string;
  split: string;
  family: string;
  dims: [nx: number, ny: number, nz: number];
  reynolds: number;
  /** Reference length in cells. */
  length: number;
  /** Frontal area in cells². */
  area: number;
  /** Force divided by dynamic pressure and frontal area. */
  coefficients: [drag: number, side: number, lift: number];
  steady: boolean;
  steps: number;
  seconds: number;
}

export interface FlowCase {
  header: FlowHeader;
  sdf: Float32Array;
  /** Velocity over inlet speed and pressure coefficient, interleaved per cell. */
  field: Float32Array;
}

/** Units per quantisation step for sdf, u, v, w, cp. Mirrored in training/windtunnel/data.py. */
export const STEPS = [1 / 512, 1 / 2048, 1 / 2048, 1 / 2048, 1 / 1024] as const;
const SDF_LIMIT = 24;

export function writeFlow(path: string, { header, sdf, field }: FlowCase): void {
  const n = sdf.length;
  const nx = header.dims[0];
  const data = new Int16Array(n * 5);
  for (let c = 0; c < 5; c++) {
    let previous = 0;
    for (let i = 0; i < n; i++) {
      if (i % nx === 0) previous = 0;
      const v = c === 0 ? Math.min(SDF_LIMIT, Math.max(-SDF_LIMIT, sdf[i])) : field[i * 4 + c - 1];
      const q = Math.min(32767, Math.max(-32768, Math.round(v / STEPS[c])));
      data[c * n + i] = q - previous; // wraps; undone by wrapping addition
      previous = q;
    }
  }
  const json = Buffer.from(JSON.stringify(header));
  const head = Buffer.alloc(8);
  head.write("FLOW", 0, "latin1");
  head.writeUInt32LE(json.length, 4);
  const payload = zstdCompressSync(splitBytes(data), {
    params: { [constants.ZSTD_c_compressionLevel]: 6 },
  });
  // Write-then-rename: an interrupted run never leaves a truncated case behind.
  writeFileSync(`${path}.part`, Buffer.concat([head, json, payload]));
  renameSync(`${path}.part`, path);
}

export function readFlow(path: string): FlowCase {
  const raw = readFileSync(path);
  if (raw.toString("latin1", 0, 4) !== "FLOW") throw new Error(`${path} is not a flow file`);
  const size = raw.readUInt32LE(4);
  const header: FlowHeader = JSON.parse(raw.toString("utf8", 8, 8 + size));
  const bytes = zstdDecompressSync(raw.subarray(8 + size));
  const half = bytes.length / 2;
  const n = half / 5;
  const nx = header.dims[0];
  const sdf = new Float32Array(n);
  const field = new Float32Array(n * 4);
  for (let c = 0; c < 5; c++) {
    let value = 0;
    for (let i = 0; i < n; i++) {
      const k = c * n + i;
      const delta = bytes[k] | (bytes[half + k] << 8);
      value = (((i % nx === 0 ? 0 : value) + delta) << 16) >> 16;
      if (c === 0) sdf[i] = value * STEPS[0];
      else field[i * 4 + c - 1] = value * STEPS[c];
    }
  }
  return { header, sdf, field };
}

/** Low bytes first, then high bytes: high bytes of differences are nearly all equal. */
function splitBytes(data: Int16Array): Uint8Array {
  const out = new Uint8Array(data.length * 2);
  for (let i = 0; i < data.length; i++) {
    out[i] = data[i] & 0xff;
    out[data.length + i] = (data[i] >> 8) & 0xff;
  }
  return out;
}
