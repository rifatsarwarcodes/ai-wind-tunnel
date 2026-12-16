import {
  eulerToMatrix,
  FAMILIES,
  type Family,
  type Mat3,
  randomRotation,
  rng,
  type Sdf,
} from "@tunnel/geometry";

/** Reynolds numbers, based on overall length, that the model is trained and calibrated for. */
export const REYNOLDS = { min: 20, max: 300 } as const;

export const SPLITS = ["train", "calibration", "test", "unfamiliar"] as const;
export type Split = (typeof SPLITS)[number];

export interface Case {
  id: string;
  split: Split;
  family: string;
  shape: Sdf;
  rotation: Mat3;
  reynolds: number;
}

/**
 * Case `index` of a split. Every case is a new shape in a new attitude at a new speed: cases are
 * therefore exchangeable, which is the assumption behind the calibrated error bounds.
 */
export function makeCase(split: Split, index: number): Case {
  const r = rng((SPLITS.indexOf(split) + 1) * 1_000_003 + index * 7919);
  const pool: readonly Family[] = FAMILIES.filter((f) => f.trained === (split !== "unfamiliar"));
  const family = pool[index % pool.length];
  const shape = family.make(r);
  const rotation =
    family.cruise && r.next() < 0.5
      ? eulerToMatrix({ pitch: r.range(-20, 20), yaw: r.range(-20, 20), roll: r.range(-10, 10) })
      : randomRotation(r);
  return {
    id: `${split}-${String(index).padStart(5, "0")}`,
    split,
    family: family.name,
    shape,
    rotation,
    reynolds: r.logRange(REYNOLDS.min, REYNOLDS.max),
  };
}
