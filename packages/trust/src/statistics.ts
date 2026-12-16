const ascending = (values: ArrayLike<number>): Float64Array => Float64Array.from(values).sort();

/** Plain empirical quantile (nearest rank). */
export function quantile(values: ArrayLike<number>, q: number): number {
  const sorted = ascending(values);
  return sorted[Math.min(sorted.length - 1, Math.max(0, Math.ceil(q * sorted.length) - 1))];
}

/**
 * The split-conformal quantile. A new score drawn from the same population is at most this value
 * with probability `coverage` or more, whatever the distribution, for any sample size. Returns
 * infinity when there are too few scores to promise that coverage.
 */
export function conformalQuantile(scores: ArrayLike<number>, coverage: number): number {
  const rank = Math.ceil((scores.length + 1) * coverage);
  return rank > scores.length ? Number.POSITIVE_INFINITY : ascending(scores)[rank - 1];
}

/** Ranks from 1, ties sharing their average rank. */
function ranks(values: readonly number[]): number[] {
  const order = values.map((_, i) => i).sort((a, b) => values[a] - values[b]);
  const out = new Array<number>(values.length);
  for (let i = 0; i < order.length; ) {
    let j = i;
    while (j + 1 < order.length && values[order[j + 1]] === values[order[i]]) j++;
    for (let k = i; k <= j; k++) out[order[k]] = (i + j) / 2 + 1;
    i = j + 1;
  }
  return out;
}

/** Rank correlation: does a higher score mean a higher error? 1 is a perfect ordering. */
export function spearman(a: readonly number[], b: readonly number[]): number {
  const [x, y] = [ranks(a), ranks(b)];
  const mean = (a.length + 1) / 2;
  let [xy, xx, yy] = [0, 0, 0];
  for (let i = 0; i < x.length; i++) {
    xy += (x[i] - mean) * (y[i] - mean);
    xx += (x[i] - mean) ** 2;
    yy += (y[i] - mean) ** 2;
  }
  return xy / Math.sqrt(xx * yy);
}

/** Probability that a randomly chosen positive case scores above a randomly chosen negative one. */
export function auroc(scores: readonly number[], positive: readonly boolean[]): number {
  const r = ranks(scores);
  const count = positive.filter(Boolean).length;
  const sum = r.reduce((s, rank, i) => s + (positive[i] ? rank : 0), 0);
  return (sum - (count * (count + 1)) / 2) / (count * (positive.length - count));
}

/** Least squares with an intercept, by normal equations. `rows[i]` are the features of sample i. */
export function leastSquares(rows: readonly (readonly number[])[], y: readonly number[]): number[] {
  const x = rows.map((r) => [1, ...r]);
  const n = x[0].length;
  const m = Array.from({ length: n }, (_, i) => [
    ...Array.from({ length: n }, (_, j) => x.reduce((s, r) => s + r[i] * r[j], i === j ? 1e-6 : 0)),
    x.reduce((s, r, k) => s + r[i] * y[k], 0),
  ]);
  for (let c = 0; c < n; c++) {
    const pivot = m.reduce(
      (b, row, i) => (i >= c && Math.abs(row[c]) > Math.abs(m[b][c]) ? i : b),
      c,
    );
    [m[c], m[pivot]] = [m[pivot], m[c]];
    for (let r = 0; r < n; r++) {
      if (r === c) continue;
      const f = m[r][c] / m[c][c];
      for (let k = c; k <= n; k++) m[r][k] -= f * m[c][k];
    }
  }
  return m.map((row, i) => row[n] / row[i]);
}
