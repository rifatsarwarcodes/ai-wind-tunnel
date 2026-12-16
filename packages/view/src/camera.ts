/** Orbit camera. z is up and the stream runs along +x. Angles are in radians. */
export interface Camera {
  target: readonly [number, number, number];
  distance: number;
  azimuth: number;
  elevation: number;
}

export interface Viewport {
  /** Column-major view-projection matrix. */
  matrix: Float32Array;
  eye: [number, number, number];
  right: [number, number, number];
  up: [number, number, number];
  forward: [number, number, number];
  aspect: number;
  /** tan of half the vertical field of view. */
  slope: number;
}

const FIELD_OF_VIEW = 30;
const [NEAR, FAR] = [2, 1200];

export function orbit({ target, distance, azimuth, elevation }: Camera, aspect: number): Viewport {
  const [ca, sa] = [Math.cos(azimuth), Math.sin(azimuth)];
  const [ce, se] = [Math.cos(elevation), Math.sin(elevation)];
  const back = [ca * ce, sa * ce, se];
  const forward: [number, number, number] = [-back[0], -back[1], -back[2]];
  const right: [number, number, number] = [-sa, ca, 0];
  const up: [number, number, number] = [-ca * se, -sa * se, ce];
  const eye = target.map((t, i) => t + back[i] * distance) as [number, number, number];
  const slope = Math.tan((FIELD_OF_VIEW * Math.PI) / 360);
  // Portrait screens widen the view so the whole tunnel length still fits.
  const reach = slope * Math.max(1, 1.75 / aspect);
  const dot = (a: readonly number[]): number => a[0] * eye[0] + a[1] * eye[1] + a[2] * eye[2];
  const [sx, sy] = [1 / (reach * aspect), 1 / reach];
  const [za, zb] = [FAR / (FAR - NEAR), (-NEAR * FAR) / (FAR - NEAR)];
  const depth = -dot(forward);
  const matrix = new Float32Array(16);
  for (let i = 0; i < 3; i++) {
    matrix[i * 4] = sx * right[i];
    matrix[i * 4 + 1] = sy * up[i];
    matrix[i * 4 + 2] = za * forward[i];
    matrix[i * 4 + 3] = forward[i];
  }
  matrix.set([-sx * dot(right), -sy * dot(up), za * depth + zb, depth], 12);
  return { matrix, eye, right, up, forward, aspect, slope: reach };
}

/** Whether a pointer at normalised device coordinates falls on a sphere. */
export function pickSphere(
  view: Viewport,
  x: number,
  y: number,
  center: readonly number[],
  radius: number,
): boolean {
  const ray = view.forward.map(
    (f, i) => f + view.slope * (x * view.aspect * view.right[i] + y * view.up[i]),
  );
  const size = Math.hypot(...ray);
  const to = center.map((c, i) => c - view.eye[i]);
  const along = to.reduce((s, t, i) => s + (t * ray[i]) / size, 0);
  const miss = Math.sqrt(Math.max(0, to.reduce((s, t) => s + t * t, 0) - along * along));
  return along > 0 && miss < radius;
}
