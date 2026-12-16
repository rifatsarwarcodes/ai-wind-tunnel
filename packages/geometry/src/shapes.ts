import type { Rng } from "./rng.ts";

/** Signed distance (or a close bound of it), negative inside. Nose towards -x, z up. */
export type Sdf = (x: number, y: number, z: number) => number;

const { abs, cos, hypot, max, min, PI, sin, sqrt } = Math;
const DEG = PI / 180;

const translate =
  (s: Sdf, dx: number, dy: number, dz: number): Sdf =>
  (x, y, z) =>
    s(x - dx, y - dy, z - dz);
const union =
  (...parts: Sdf[]): Sdf =>
  (x, y, z) => {
    let d = Infinity;
    for (const p of parts) d = min(d, p(x, y, z));
    return d;
  };
const subtract =
  (a: Sdf, b: Sdf): Sdf =>
  (x, y, z) =>
    max(a(x, y, z), -b(x, y, z));
/** Union with a fillet of radius `k` (polynomial smooth minimum). */
const blend =
  (a: Sdf, b: Sdf, k: number): Sdf =>
  (x, y, z) => {
    const [p, q] = [a(x, y, z), b(x, y, z)];
    const h = max(k - abs(p - q), 0) / k;
    return min(p, q) - h * h * k * 0.25;
  };
/** Rotates about y (nose up), z (nose sideways) or x (bank). */
const rotate = (s: Sdf, axis: "x" | "y" | "z", degrees: number): Sdf => {
  const [c, n] = [cos(degrees * DEG), sin(degrees * DEG)];
  if (axis === "x") return (x, y, z) => s(x, c * y + n * z, -n * y + c * z);
  if (axis === "y") return (x, y, z) => s(c * x - n * z, y, n * x + c * z);
  return (x, y, z) => s(c * x + n * y, -n * x + c * y, z);
};

const ellipsoid =
  (a: number, b: number, c: number): Sdf =>
  (x, y, z) => {
    const k = hypot(x / a, y / b, z / c);
    const g = hypot(x / (a * a), y / (b * b), z / (c * c));
    return g < 1e-9 ? -min(a, b, c) : (k * (k - 1)) / g;
  };
const box =
  (a: number, b: number, c: number, r = 0): Sdf =>
  (x, y, z) => {
    const [p, q, s] = [abs(x) - a + r, abs(y) - b + r, abs(z) - c + r];
    return hypot(max(p, 0), max(q, 0), max(s, 0)) + min(max(p, q, s), 0) - r;
  };
/** Revolves the profile `radius(t)`, t in [0,1] nose to tail, around x. */
const revolve =
  (half: number, radius: (t: number) => number): Sdf =>
  (x, y, z) => {
    const t = min(1, max(0, (x + half) / (2 * half)));
    const radial = hypot(y, z) - radius(t);
    return max(radial * 0.9, abs(x) - half);
  };
const frustum = (half: number, r0: number, r1: number): Sdf =>
  revolve(half, (t) => r0 + (r1 - r0) * t);
const capsule =
  (half: number, r: number): Sdf =>
  (x, y, z) =>
    hypot(x - min(half, max(-half, x)), y, z) - r;
const disc =
  (r: number, half: number): Sdf =>
  (x, y, z) => {
    const [p, q] = [hypot(x, y) - r, abs(z) - half];
    return hypot(max(p, 0), max(q, 0)) + min(max(p, q), 0);
  };
const ring =
  (major: number, minor: number): Sdf =>
  (x, y, z) =>
    hypot(hypot(x, y) - major, z) - minor;

interface WingSpec {
  chord: number;
  halfSpan: number;
  taper: number;
  sweep: number;
  thickness: number;
  camber: number;
  dihedral: number;
}

/** NACA four-digit section with linear taper, spanning y and centred at mid-chord. */
const wing =
  (w: WingSpec): Sdf =>
  (x, y, z) => {
    const s = min(1, abs(y) / w.halfSpan);
    const chord = w.chord * (1 - (1 - w.taper) * s);
    const lead = -w.chord / 2 + abs(y) * Math.tan(w.sweep * DEG);
    const t = (x - lead) / chord;
    const c = min(1, max(0, t));
    const p = 0.4;
    const line =
      c < p
        ? (w.camber / (p * p)) * (2 * p * c - c * c)
        : (w.camber / ((1 - p) * (1 - p))) * (1 - 2 * p + 2 * p * c - c * c);
    const half =
      5 *
      w.thickness *
      (0.2969 * sqrt(c) - 0.126 * c - 0.3516 * c * c + 0.2843 * c ** 3 - 0.1036 * c ** 4);
    const surface =
      (abs(z - abs(y) * Math.tan(w.dihedral * DEG) - line * chord) - half * chord) * 0.85;
    return max(surface, (abs(t - 0.5) - 0.5) * chord, abs(y) - w.halfSpan);
  };

const car = (r: Rng): Sdf => {
  const [l, w, h] = [1, r.range(0.36, 0.46), r.range(0.14, 0.22)];
  const body = box(l, w, h, r.range(0.04, 0.13));
  const cabinLength = r.range(0.35, 0.65);
  const cabinHeight = r.range(0.14, 0.26);
  const cabin = translate(
    rotate(box(cabinLength, w * r.range(0.75, 0.95), cabinHeight, 0.1), "y", r.range(-6, 4)),
    r.range(-0.05, l - cabinLength),
    0,
    h + cabinHeight * 0.5,
  );
  const radius = h * r.range(0.65, 0.85);
  const wheel = rotate(disc(radius, 0.07), "x", 90);
  const axle = r.range(0.55, 0.7);
  const wheels = [-axle, axle].flatMap((x) =>
    [-w + 0.07, w - 0.07].map((y) => translate(wheel, x, y, -h)),
  );
  return union(blend(body, cabin, r.range(0.05, 0.25)), ...wheels);
};

const finned = (r: Rng): Sdf => {
  const radius = r.range(0.14, 0.32);
  const nose = r.range(0.15, 0.45);
  const tail = r.range(0.3, 1);
  const hull = revolve(1, (t) =>
    t < nose
      ? radius * sqrt(max(0, 1 - (1 - t / nose) ** 2))
      : radius * (1 - (1 - tail) * max(0, (t - 0.6) / 0.4) ** 1.5),
  );
  const count = r.int(0, 4);
  const fin = translate(box(r.range(0.1, 0.2), 0.035, r.range(0.12, 0.28)), 0.78, 0, radius);
  return union(
    hull,
    ...Array.from({ length: count }, (_, i) => rotate(fin, "x", (360 * i) / count)),
  );
};

const primitive = (r: Rng): Sdf => {
  const size = (): number => r.range(0.2, 0.6);
  const kinds: (() => Sdf)[] = [
    () => ellipsoid(size(), size(), size()),
    () => box(size(), size(), size(), r.range(0.02, 0.15)),
    () => frustum(size(), size(), r.range(0.05, 0.5)),
    () => capsule(size(), r.range(0.12, 0.35)),
  ];
  return rotate(rotate(r.pick(kinds)(), "y", r.range(-90, 90)), "z", r.range(-90, 90));
};

const drone = (r: Rng): Sdf => {
  const reach = r.range(0.55, 0.75);
  const rotor = r.range(0.24, 0.36);
  const hub = ellipsoid(r.range(0.28, 0.42), r.range(0.18, 0.26), r.range(0.1, 0.17));
  const parts = [45, 135, 225, 315].flatMap((a) => {
    const [x, y] = [reach * cos(a * DEG), reach * sin(a * DEG)];
    const arm = rotate(translate(capsule(reach / 2, 0.05), reach / 2, 0, 0), "z", a);
    return [arm, translate(ring(rotor, 0.055), x, y, 0.05), translate(disc(0.1, 0.07), x, y, 0.02)];
  });
  return blend(hub, union(...parts), 0.05);
};

const aircraft = (r: Rng): Sdf => {
  const radius = r.range(0.1, 0.15);
  const hull = revolve(1, (t) => radius * min(1, sqrt(t / 0.15), sqrt(max(0, 1.02 - t) / 0.45)));
  const main = wing({
    chord: r.range(0.35, 0.5),
    halfSpan: r.range(0.75, 1),
    taper: r.range(0.35, 0.8),
    sweep: r.range(0, 30),
    thickness: 0.18,
    camber: 0.02,
    dihedral: r.range(0, 6),
  });
  const tail = wing({
    chord: 0.24,
    halfSpan: 0.36,
    taper: 0.6,
    sweep: 20,
    thickness: 0.22,
    camber: 0,
    dihedral: 0,
  });
  return union(
    hull,
    translate(main, -0.05, 0, 0),
    translate(tail, 0.82, 0, 0.02),
    translate(box(0.12, 0.03, 0.16), 0.84, 0, 0.2),
  );
};

export interface Family {
  name: string;
  /** Families with `trained: false` are never shown to the model; they test its self-doubt. */
  trained: boolean;
  /** Streamlined families spend half their samples near a cruise attitude. */
  cruise: boolean;
  make(r: Rng): Sdf;
}

export const FAMILIES: readonly Family[] = [
  {
    name: "ellipsoid",
    trained: true,
    cruise: false,
    make: (r) => ellipsoid(1, r.range(0.25, 1), r.range(0.2, 1)),
  },
  {
    name: "box",
    trained: true,
    cruise: false,
    make: (r) => box(1, r.range(0.2, 1), r.range(0.15, 1), r.range(0, 0.15)),
  },
  {
    name: "cylinder",
    trained: true,
    cruise: false,
    make: (r) => frustum(r.range(0.15, 1), r.range(0.25, 0.8), r.range(0.1, 0.8)),
  },
  {
    name: "capsule",
    trained: true,
    cruise: false,
    make: (r) => capsule(r.range(0.1, 0.8), r.range(0.2, 0.5)),
  },
  {
    name: "wing",
    trained: true,
    cruise: true,
    make: (r) =>
      wing({
        chord: r.range(0.5, 1),
        halfSpan: r.range(0.5, 1),
        taper: r.range(0.3, 1),
        sweep: r.range(0, 40),
        thickness: r.range(0.12, 0.28),
        camber: r.range(0, 0.07),
        dihedral: r.range(0, 8),
      }),
  },
  { name: "car", trained: true, cruise: true, make: car },
  { name: "finned", trained: true, cruise: true, make: finned },
  {
    name: "composite",
    trained: true,
    cruise: false,
    make: (r) => {
      let shape = primitive(r);
      for (let i = r.int(1, 3); i > 0; i--) {
        const part = translate(
          primitive(r),
          r.range(-0.5, 0.5),
          r.range(-0.5, 0.5),
          r.range(-0.5, 0.5),
        );
        shape = r.next() < 0.75 ? blend(shape, part, r.range(0.02, 0.2)) : union(shape, part);
      }
      return shape;
    },
  },
  { name: "drone", trained: false, cruise: true, make: drone },
  { name: "aircraft", trained: false, cruise: true, make: aircraft },
  { name: "ring", trained: false, cruise: false, make: (r) => ring(0.7, r.range(0.12, 0.28)) },
  {
    name: "cup",
    trained: false,
    cruise: false,
    make: (r) =>
      subtract(
        ellipsoid(0.8, 0.8, 0.8),
        translate(ellipsoid(0.7, 0.62, 0.62), r.range(-0.6, -0.3), 0, 0),
      ),
  },
];

export const sampleShape = (family: Family, r: Rng): Sdf => family.make(r);

export interface GalleryItem {
  id: string;
  name: string;
  /** Whether the shape belongs to a family the model was trained on. */
  familiar: boolean;
  sdf: Sdf;
}

const fixed = (v: number): Rng => ({
  next: () => v,
  range: (a, b) => a + (b - a) * v,
  logRange: (a, b) => a * (b / a) ** v,
  int: (a, b) => a + Math.floor((b - a + 1) * v),
  pick: (items) => items[Math.floor(items.length * v)],
  normal: () => 0,
});

/** Shapes offered in the studio before anything is uploaded. */
export const GALLERY: readonly GalleryItem[] = [
  { id: "car", name: "Car", familiar: true, sdf: car(fixed(0.5)) },
  {
    id: "wing",
    name: "Wing",
    familiar: true,
    sdf: wing({
      chord: 0.75,
      halfSpan: 0.95,
      taper: 0.55,
      sweep: 18,
      thickness: 0.17,
      camber: 0.04,
      dihedral: 3,
    }),
  },
  { id: "drone", name: "Drone", familiar: false, sdf: drone(fixed(0.5)) },
  { id: "aircraft", name: "Aircraft", familiar: false, sdf: aircraft(fixed(0.5)) },
  { id: "rocket", name: "Rocket", familiar: true, sdf: finned(fixed(0.7)) },
  { id: "sphere", name: "Sphere", familiar: true, sdf: ellipsoid(1, 1, 1) },
  { id: "cube", name: "Cube", familiar: true, sdf: box(1, 1, 1, 0.03) },
  { id: "ring", name: "Ring", familiar: false, sdf: ring(0.7, 0.2) },
];
