/**
 * The numerical wind tunnel: geometry of the test section and its units.
 *
 * All packages share this definition. Training data, predictions and verification runs therefore
 * describe the same physical set-up, and an AI error can never be confused with a set-up mismatch.
 */
export interface Grid {
  /** Cells along the stream. */
  nx: number;
  ny: number;
  nz: number;
}

/** Default test section. The body is centred at `center`, leaving room for the wake. */
export const TUNNEL = {
  nx: 128,
  ny: 64,
  nz: 64,
  center: [40, 32, 32],
} as const;

/** Inlet speed in lattice units. Mach 0.14, so compressibility error stays near one percent. */
export const U_INLET = 0.08;

export const cells = (g: Grid): number => g.nx * g.ny * g.nz;

export interface Flow {
  /** Reynolds number based on `length`. */
  reynolds: number;
  /** Reference length in lattice cells. */
  length: number;
}

export const latticeViscosity = ({ reynolds, length }: Flow): number =>
  (U_INLET * length) / reynolds;
