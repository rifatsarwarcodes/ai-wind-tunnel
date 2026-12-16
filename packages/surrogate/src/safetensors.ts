export interface Tensors {
  metadata: Record<string, string>;
  /** Values widened to single precision. */
  get(name: string): Float32Array;
  shape(name: string): readonly number[];
}

interface Entry {
  dtype: string;
  shape: number[];
  data_offsets: [number, number];
}

/** Reads the safetensors container (8-byte header length, JSON header, raw data). */
export function parseSafetensors(data: ArrayBuffer): Tensors {
  const size = Number(new DataView(data).getBigUint64(0, true));
  if (8 + size > data.byteLength) throw new Error("The model file is truncated");
  const header: Record<string, Entry> & { __metadata__?: Record<string, string> } = JSON.parse(
    new TextDecoder().decode(new Uint8Array(data, 8, size)),
  );
  const entry = (name: string): Entry => {
    const found = header[name];
    if (!found) throw new Error(`The model file has no tensor named ${name}`);
    return found;
  };
  return {
    metadata: header.__metadata__ ?? {},
    shape: (name) => entry(name).shape,
    get: (name) => {
      const { dtype, data_offsets: range } = entry(name);
      const bytes = data.slice(8 + size + range[0], 8 + size + range[1]);
      if (dtype === "F32") return new Float32Array(bytes);
      if (dtype === "F16") return Float32Array.from(new Uint16Array(bytes), halfToFloat);
      throw new Error(`Unsupported tensor type ${dtype}`);
    },
  };
}

export function halfToFloat(h: number): number {
  const sign = h & 0x8000 ? -1 : 1;
  const exponent = (h >> 10) & 0x1f;
  const fraction = h & 0x3ff;
  if (exponent === 0) return sign * fraction * 2 ** -24;
  if (exponent === 31) return fraction ? Number.NaN : sign * Number.POSITIVE_INFINITY;
  return sign * (1 + fraction / 1024) * 2 ** (exponent - 15);
}
