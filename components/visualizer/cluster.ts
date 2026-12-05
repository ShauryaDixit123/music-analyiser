/**
 * Unsupervised clean-up of a whole-track spectrogram. The frequency-grouping
 * step is pluggable (see cluster1d.ts): k-means, Gaussian mixture, mean-shift,
 * DBSCAN or agglomerative clustering all run on the same prepared input.
 *
 * 0. Prominence: each cell's level minus a local baseline — the typical level of
 *    nearby frequencies (removes broadband hiss) or the median level of that
 *    moment across all frequencies (removes clicks/drums), whichever is higher.
 * 1. Signal vs. noise: 2-means on the prominence values splits cells into
 *    "background" and "something stands out here". The midpoint between the
 *    two centroids becomes the noise threshold.
 * 2. Frequency clusters: weighted k-means on the log-frequency position of
 *    every signal cell groups energy into k bands (each cell weighted by how far
 *    it rises above the threshold). k is chosen automatically (autoKmeans1d):
 *    the weighted silhouette — how close each frequency is to its own cluster
 *    versus the nearest other — plus a minimum one-semitone distance between
 *    cluster centres. Touching bands with no dip between are merged.
 * 3. Cancellation: clusters with under 1/20 of the strongest cluster's energy
 *    (or beyond the user's "keep strongest N") are dropped, and kept ones are
 *    trimmed to ±2σ around their centre. Everything else is zeroed.
 *
 * The k-means runs operate on histograms (256 prominence bins, ROWS frequency
 * rows) rather than on raw cells, so re-clustering is instant.
 */

import { hzAt, MAX_HZ, MIN_HZ, type Analysis } from "./analyze";
import { kmeans1d, runMethod, silhouette1d, type ClusterMethod } from "./cluster1d";

export type { ClusterMethod } from "./cluster1d";
/** Method used when none is given (the winner of the benchmark in docs/clustering-report.md). */
export const DEFAULT_METHOD: ClusterMethod = "gmm";

export interface FreqCluster {
  /** Centre of the band, in Hz (energy-weighted). */
  hz: number;
  /** Band kept after trimming to ±2σ, in Hz. */
  loHz: number;
  hiHz: number;
  /** Share of all above-noise energy that fell in this cluster (0..1). */
  share: number;
  kept: boolean;
  /** Fractional row index of the centre, and the kept row range. */
  centerRow: number;
  rowLo: number;
  rowHi: number;
  /** Loudness of this band over time (one value per frame, cleaned data). */
  envelope: Float32Array;
}

export interface Clustering {
  method: ClusterMethod;
  /** Number of bands after merging. */
  k: number;
  /** Number of clusters the method found, before merging. */
  chosenK: number;
  /** Weighted silhouette of the chosen k (−1..1, higher = better separated). */
  silhouette: number;
  keep: number;
  /** Prominence threshold found by 2-means, on the 0..1 loudness scale. */
  noiseFloor: number;
  /** Sorted low → high frequency. */
  clusters: FreqCluster[];
  /** Cleaned spectrogram, same layout as Analysis.data. */
  data: Float32Array;
  rowMax: Float32Array;
  rowMean: Float32Array;
  /** Fraction of above-noise energy that survived. */
  keptShare: number;
}

const SIGMA_KEEP = 2;

/** How many clusters are "strong": at least 1/20 of the strongest cluster's energy. */
export function autoKeep(shares: number[]) {
  const top = Math.max(0, ...shares);
  return Math.max(1, shares.filter((s) => s > 0 && s >= top / 20).length);
}

function quantile(xs: ArrayLike<number>, q: number) {
  const a = Array.from(xs).sort((x, y) => x - y);
  return a.length ? a[Math.floor((a.length - 1) * q)] : 0;
}

export interface ClusterOptions {
  method?: ClusterMethod;
  /** Fixed k (k-means only); omit to choose automatically. */
  k?: number | null;
  /** Keep only the N strongest bands; omit for automatic. */
  keep?: number | null;
}

export function clusterFrequencies(a: Analysis, opts: ClusterOptions = {}): Clustering {
  const method = opts.method ?? DEFAULT_METHOD;
  const k = opts.k ?? null;
  const keep = opts.keep ?? null;
  const { frames, rows, data } = a;

  // --- 0. Prominence above the local baseline ---
  const WIN = Math.round(rows / 20); // ±half an octave on a 10-octave axis
  const rowBase = new Float64Array(rows);
  for (let r = 0; r < rows; r++) {
    // Low quantile: a bass tone smears over many log rows and would inflate a median.
    rowBase[r] = quantile(a.rowMean.subarray(Math.max(0, r - WIN), Math.min(rows, r + WIN + 1)), 0.25);
  }
  const frameBase = new Float64Array(frames);
  for (let f = 0; f < frames; f++) frameBase[f] = quantile(data.subarray(f * rows, (f + 1) * rows), 0.5);
  const prom = new Float32Array(frames * rows);
  for (let f = 0; f < frames; f++) {
    for (let r = 0; r < rows; r++) {
      prom[f * rows + r] = Math.max(0, data[f * rows + r] - Math.max(rowBase[r], frameBase[f]));
    }
  }

  // --- 1. Noise threshold: 2-means on a prominence histogram (ignoring ~0) ---
  const BINS = 256;
  const hist = new Float64Array(BINS);
  const binVal = Float64Array.from({ length: BINS }, (_, i) => (i + 0.5) / BINS);
  for (let i = 0; i < prom.length; i++) {
    const v = prom[i];
    if (v > 0.01) hist[Math.min(BINS - 1, Math.floor(v * BINS))]++;
  }
  const lvl = kmeans1d(binVal, hist, 2, 3).centers.sort((x, y) => x - y);
  const noiseFloor = lvl.length === 2 ? (lvl[0] + lvl[1]) / 2 : 0.1;

  // --- 2. Frequency clusters: weighted k-means over log-frequency rows ---
  const rowW = new Float64Array(rows);
  for (let i = 0; i < prom.length; i++) {
    const v = prom[i] - noiseFloor;
    if (v > 0) rowW[i % rows] += v;
  }
  const totalW = rowW.reduce((s, w) => s + w, 0) || 1;
  const rowIdx = Float64Array.from({ length: rows }, (_, r) => r);
  const semitone = rows / (12 * Math.log2(MAX_HZ / MIN_HZ));
  const run =
    k === null
      ? runMethod(method, rowIdx, rowW, semitone)
      : (() => {
          const r = kmeans1d(rowIdx, rowW, k);
          return { ...r, k: r.centers.length, score: silhouette1d(rowIdx, rowW, r.assign, r.centers.length) };
        })();
  const { centers, assign } = run;
  const silhouette = run.score;

  /** Weighted centre / spread of a set of rows. */
  const stats = (inCluster: (r: number) => boolean) => {
    let w = 0;
    let m = 0;
    let lo = rows;
    let hi = -1;
    for (let r = 0; r < rows; r++) {
      if (!inCluster(r) || rowW[r] <= 0) continue;
      w += rowW[r];
      m += rowW[r] * r;
      lo = Math.min(lo, r);
      hi = Math.max(hi, r);
    }
    const center = m / (w || 1);
    let v = 0;
    for (let r = lo; r <= hi; r++) if (inCluster(r)) v += rowW[r] * (r - center) ** 2;
    const sigma = Math.max(1, Math.sqrt(v / (w || 1)));
    return { w, center, sigma, lo, hi };
  };

  // Trimmed bands, low → high.
  let bands = centers
    .map((_, c) => {
      const s = stats((r) => assign[r] === c);
      return {
        w: s.w,
        rowLo: Math.max(s.lo, Math.floor(s.center - SIGMA_KEEP * s.sigma)),
        rowHi: Math.min(s.hi, Math.ceil(s.center + SIGMA_KEEP * s.sigma)),
      };
    })
    .filter((b) => b.w > 0 && b.rowHi >= b.rowLo)
    .sort((x, y) => x.rowLo - y.rowLo);

  // Merge neighbours that are really one peak k-means split in two: they touch
  // AND energy stays high across the seam (separate notes have a dip between).
  const peakIn = (lo: number, hi: number) => {
    let m = 0;
    for (let r = lo; r <= hi; r++) m = Math.max(m, rowW[r]);
    return m;
  };
  const merged: typeof bands = [];
  for (const b of bands) {
    const last = merged[merged.length - 1];
    const seam = last ? Math.min(rowW[last.rowHi], rowW[b.rowLo]) : 0;
    const smaller = last ? Math.min(peakIn(last.rowLo, last.rowHi), peakIn(b.rowLo, b.rowHi)) : 0;
    if (last && b.rowLo <= last.rowHi + 1 && seam >= 0.5 * smaller) {
      last.rowHi = Math.max(last.rowHi, b.rowHi);
      last.w += b.w;
    } else merged.push({ ...b });
  }
  bands = merged;

  const raw = bands.map((b) => {
    const s = stats((r) => r >= b.rowLo && r <= b.rowHi);
    return { center: s.center, share: b.w / totalW, rowLo: b.rowLo, rowHi: b.rowHi };
  });

  // --- 3. Keep the strongest clusters, cancel the rest ---
  const keepN = Math.min(raw.length, keep ?? autoKeep(raw.map((c) => c.share)));
  const ranked = raw.map((c, i) => [c.share, i] as const).sort((x, y) => y[0] - x[0]);
  const keptSet = new Set(ranked.slice(0, keepN).map(([, i]) => i));

  const rowKeep = new Uint8Array(rows);
  raw.forEach((c, i) => {
    if (keptSet.has(i)) for (let r = c.rowLo; r <= c.rowHi; r++) rowKeep[r] = 1;
  });

  const clean = new Float32Array(frames * rows);
  const rowMax = new Float32Array(rows);
  const rowMean = new Float32Array(rows);
  let peak = 0;
  for (let i = 0; i < prom.length; i++) if (rowKeep[i % rows] && prom[i] > peak) peak = prom[i];
  const span = peak - noiseFloor || 1;
  let keptW = 0;
  for (let f = 0; f < frames; f++) {
    for (let r = 0; r < rows; r++) {
      if (!rowKeep[r]) continue;
      const v = prom[f * rows + r] - noiseFloor;
      if (v <= 0) continue;
      keptW += v;
      const out = Math.min(1, v / span); // stretch what survives back to the full 0..1 range
      clean[f * rows + r] = out;
      if (out > rowMax[r]) rowMax[r] = out;
      rowMean[r] += out / frames;
    }
  }

  const envelopeOf = (lo: number, hi: number) => {
    const env = new Float32Array(frames);
    for (let f = 0; f < frames; f++) {
      let e = 0;
      for (let r = lo; r <= hi; r++) e += Math.max(0, prom[f * rows + r] - noiseFloor);
      env[f] = e;
    }
    return env;
  };

  const clusters: FreqCluster[] = raw
    .map((c, i) => ({
      hz: hzAt((c.center + 0.5) / rows),
      loHz: hzAt(c.rowLo / rows),
      hiHz: hzAt((c.rowHi + 1) / rows),
      share: c.share,
      kept: keptSet.has(i),
      centerRow: c.center,
      rowLo: c.rowLo,
      rowHi: c.rowHi,
      envelope: envelopeOf(c.rowLo, c.rowHi),
    }))
    .sort((x, y) => x.hz - y.hz);

  return {
    method,
    k: raw.length,
    chosenK: centers.length,
    silhouette,
    keep: keepN,
    noiseFloor,
    clusters,
    data: clean,
    rowMax,
    rowMean,
    keptShare: keptW / totalW,
  };
}
