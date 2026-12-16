import type { Rng } from "./rng.ts";

/** Row-major 3x3 rotation from body axes to tunnel axes. */
export type Mat3 = readonly [
  number,
  number,
  number,
  number,
  number,
  number,
  number,
  number,
  number,
];

/** Degrees. Pitch raises the nose, yaw turns it sideways, roll banks around the stream axis. */
export interface Orientation {
  pitch: number;
  yaw: number;
  roll: number;
}

const multiply = (a: Mat3, b: Mat3): Mat3 =>
  Array.from({ length: 9 }, (_, i) => {
    const r = Math.floor(i / 3);
    const c = i % 3;
    return a[r * 3] * b[c] + a[r * 3 + 1] * b[3 + c] + a[r * 3 + 2] * b[6 + c];
  }) as unknown as Mat3;

/**
 * The stream runs along +x and +z is up. A body's nose points upstream (-x), so positive pitch
 * tilts -x towards +z.
 */
export function eulerToMatrix({ pitch, yaw, roll }: Orientation): Mat3 {
  const rad = Math.PI / 180;
  const [cp, sp] = [Math.cos(pitch * rad), Math.sin(pitch * rad)];
  const [cy, sy] = [Math.cos(yaw * rad), Math.sin(yaw * rad)];
  const [cr, sr] = [Math.cos(roll * rad), Math.sin(roll * rad)];
  const p: Mat3 = [cp, 0, sp, 0, 1, 0, -sp, 0, cp];
  const y: Mat3 = [cy, -sy, 0, sy, cy, 0, 0, 0, 1];
  const r: Mat3 = [1, 0, 0, 0, cr, -sr, 0, sr, cr];
  return multiply(r, multiply(y, p));
}

/** Uniformly distributed rotation (Shoemake's quaternion method). */
export function randomRotation(r: Rng): Mat3 {
  const [u, v, w] = [r.next(), r.next() * 2 * Math.PI, r.next() * 2 * Math.PI];
  const [a, b] = [Math.sqrt(1 - u), Math.sqrt(u)];
  const [x, y, z, q] = [a * Math.sin(v), a * Math.cos(v), b * Math.sin(w), b * Math.cos(w)];
  return [
    1 - 2 * (y * y + z * z),
    2 * (x * y - z * q),
    2 * (x * z + y * q),
    2 * (x * y + z * q),
    1 - 2 * (x * x + z * z),
    2 * (y * z - x * q),
    2 * (x * z - y * q),
    2 * (y * z + x * q),
    1 - 2 * (x * x + y * y),
  ];
}
