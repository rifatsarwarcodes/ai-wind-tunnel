import {
  eulerToMatrix,
  FAMILIES,
  type Family,
  type Mat3,
  type Rng,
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
 * Case `index` of a split. Every case is a new shape in a new attitude at a new speed. All splits
 * are mixed the same way, so their cases are exchangeable, which is the assumption behind the
 * calibrated error bounds.
 *
 * Two cases out of three tumble freely. Every third is set up the way people do it, straight or
 * turned about one axis: such poses are a vanishing share of random ones, yet they are where
 * everyone starts, and drag often peaks there.
 */
export function makeCase(split: Split, index: number): Case {
  const posed = index % 3 === 2;
  const turn = Math.floor(index / 3);
  const draw = posed ? turn : index - turn;
  const r = rng((SPLITS.indexOf(split) + 1) * 1_000_003 + draw * 7919 + (posed ? 500_009 : 0));
  const pool: readonly Family[] = FAMILIES.filter((f) => f.trained === (split !== "unfamiliar"));
  const family = pool[draw % pool.length];
  const shape = family.make(r);
  return {
    id: caseId(split, index),
    split,
    family: family.name,
    shape,
    rotation: posed ? posedRotation(r) : freeRotation(r, family),
    reynolds: r.logRange(REYNOLDS.min, REYNOLDS.max),
  };
}

export const caseId = (split: Split, index: number): string =>
  `${split}-${String(index).padStart(5, "0")}`;

function freeRotation(r: Rng, family: Family): Mat3 {
  return family.cruise && r.next() < 0.5
    ? eulerToMatrix({ pitch: r.range(-20, 20), yaw: r.range(-20, 20), roll: r.range(-10, 10) })
    : randomRotation(r);
}

function posedRotation(r: Rng): Mat3 {
  const angles = { pitch: 0, yaw: 0, roll: 0 };
  const choice = r.next();
  if (choice > 0.3 && choice <= 0.7) angles.pitch = r.range(-45, 45);
  else if (choice > 0.7 && choice <= 0.9) angles.yaw = r.range(-90, 90);
  else if (choice > 0.9) angles.roll = r.range(-90, 90);
  return eulerToMatrix(angles);
}
