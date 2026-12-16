/** D3Q19. Directions are stored in opposite pairs: (1,2), (3,4), ... so `opp(i)` is cheap. */
export const DIRECTIONS: readonly (readonly [number, number, number])[] = [
  [0, 0, 0],
  [1, 0, 0],
  [-1, 0, 0],
  [0, 1, 0],
  [0, -1, 0],
  [0, 0, 1],
  [0, 0, -1],
  [1, 1, 0],
  [-1, -1, 0],
  [1, 0, 1],
  [-1, 0, -1],
  [0, 1, 1],
  [0, -1, -1],
  [1, -1, 0],
  [-1, 1, 0],
  [1, 0, -1],
  [-1, 0, 1],
  [0, 1, -1],
  [0, -1, 1],
];

export const WEIGHTS: readonly number[] = DIRECTIONS.map(([x, y, z]) => {
  const speed = x * x + y * y + z * z;
  return speed === 0 ? 1 / 3 : speed === 1 ? 1 / 18 : 1 / 36;
});

const indexOf = (x: number, y: number, z: number): number =>
  DIRECTIONS.findIndex((d) => d[0] === x && d[1] === y && d[2] === z);

export const OPPOSITE: readonly number[] = DIRECTIONS.map(([x, y, z]) =>
  indexOf(0 - x, 0 - y, 0 - z),
);
/** Direction after specular reflection at a wall normal to y (or z). */
export const MIRROR_Y: readonly number[] = DIRECTIONS.map(([x, y, z]) => indexOf(x, 0 - y, z));
export const MIRROR_Z: readonly number[] = DIRECTIONS.map(([x, y, z]) => indexOf(x, y, 0 - z));
