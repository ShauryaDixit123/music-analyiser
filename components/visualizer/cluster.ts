/**
 * Unsupervised clean-up of a whole-track spectrogram with k-means.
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
  /** Number of bands after merging. */
  k: number;
  /** k that k-means chose (best silhouette), before merging. */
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
const MAX_K = 24;

/** Small deterministic PRNG so the same file always gives the same clusters. */
function mulberry32(seed: number) {
  return () => {
    seed |= 0;
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Weighted 1-D k-means (Lloyd's algorithm) with k-means++ seeding and a few
 * restarts; returns the run with the lowest inertia.
 */
export function kmeans1d(
  xs: ArrayLike<number>,
  ws: ArrayLike<number>,
  k: number,
  restarts = 6,
  init?: number[],
) {
  const n = xs.length;
  const idx: number[] = [];
  for (let i = 0; i < n; i++) if (ws[i] > 0) idx.push(i);
  k = Math.max(1, Math.min(k, idx.length));
  const rand = mulberry32(0x5eed + k);

  let best = { centers: [] as number[], assign: new Int32Array(n), inertia: Infinity };
  for (let run = 0; run < (init ? 1 : restarts); run++) {
    // k-means++ seeding: next centre drawn ∝ weight × distance².
    const totalW = idx.reduce((s, i) => s + ws[i], 0);
    const pick = (score: (i: number) => number, total: number) => {
      let r = rand() * total;
      for (const i of idx) if ((r -= score(i)) <= 0) return xs[i];
      return xs[idx[idx.length - 1]];
    };
    const centers = init ? [...init] : [pick((i) => ws[i], totalW)];
    while (!init && centers.length < k) {
      const d2 = (i: number) => {
        let m = Infinity;
        for (const c of centers) m = Math.min(m, (xs[i] - c) ** 2);
        return ws[i] * m;
      };
      const total = idx.reduce((s, i) => s + d2(i), 0);
      if (total <= 0) break;
      centers.push(pick(d2, total));
    }

    const assign = new Int32Array(n);
    for (let iter = 0; iter < 100; iter++) {
      let moved = false;
      for (let i = 0; i < n; i++) {
        let bc = 0;
        let bd = Infinity;
        for (let c = 0; c < centers.length; c++) {
          const d = Math.abs(xs[i] - centers[c]);
          if (d < bd) {
            bd = d;
            bc = c;
          }
        }
        if (assign[i] !== bc) {
          assign[i] = bc;
          moved = true;
        }
      }
      const sum = new Float64Array(centers.length);
      const wsum = new Float64Array(centers.length);
      for (const i of idx) {
        sum[assign[i]] += xs[i] * ws[i];
        wsum[assign[i]] += ws[i];
      }
      for (let c = 0; c < centers.length; c++) if (wsum[c] > 0) centers[c] = sum[c] / wsum[c];
      if (!moved && iter > 0) break;
    }

    let inertia = 0;
    for (const i of idx) inertia += ws[i] * (xs[i] - centers[assign[i]]) ** 2;
    if (inertia < best.inertia) best = { centers: [...centers], assign, inertia };
  }
  return best;
}

/**
 * Weighted silhouette of a 1-D clustering: for each point, a = mean distance to
 * its own cluster, b = mean distance to the nearest other cluster,
 * s = (b − a) / max(a, b). Averaged with the point weights.
 */
export function silhouette1d(xs: ArrayLike<number>, ws: ArrayLike<number>, assign: Int32Array, k: number) {
  const idx: number[] = [];
  for (let i = 0; i < xs.length; i++) if (ws[i] > 0) idx.push(i);
  const sum = new Float64Array(k);
  const wsum = new Float64Array(k);
  let total = 0;
  let acc = 0;
  for (const i of idx) {
    sum.fill(0);
    wsum.fill(0);
    for (const j of idx) {
      if (i === j) continue;
      sum[assign[j]] += ws[j] * Math.abs(xs[i] - xs[j]);
      wsum[assign[j]] += ws[j];
    }
    const own = assign[i];
    if (wsum[own] <= 0) continue; // singleton: silhouette 0 by convention
    const a = sum[own] / wsum[own];
    let b = Infinity;
    for (let c = 0; c < k; c++) if (c !== own && wsum[c] > 0) b = Math.min(b, sum[c] / wsum[c]);
    if (!isFinite(b)) continue;
    acc += ws[i] * ((b - a) / Math.max(a, b, 1e-9));
    total += ws[i];
  }
  return total > 0 ? acc / total : 0;
}

/**
 * Spectral peaks of a weighted 1-D profile, strongest first, keeping only peaks
 * at least `minGap` away from every stronger peak.
 */
function peaksOf(xs: ArrayLike<number>, ws: ArrayLike<number>, minGap: number) {
  const w = (i: number) => (i >= 0 && i < ws.length ? ws[i] : 0);
  let max = 0;
  for (let i = 0; i < ws.length; i++) max = Math.max(max, ws[i]);
  const cand: number[] = [];
  for (let i = 0; i < ws.length; i++) {
    const v = ws[i];
    if (v > 0.005 * max && v >= w(i - 1) && v > w(i + 1) && v >= w(i - 2) && v > w(i + 2)) cand.push(i);
  }
  cand.sort((a, b) => ws[b] - ws[a]);
  const out: number[] = [];
  for (const i of cand) if (out.every((x) => Math.abs(x - xs[i]) >= minGap)) out.push(xs[i]);
  return out;
}

/**
 * Picks k automatically from both frequency distance and cluster separation.
 * Candidate centres are the spectral peaks (strongest first, at least `minGap`
 * — one semitone — apart). For each k, k-means starts from the k strongest
 * peaks and refines them; each result is scored with the silhouette. The
 * chosen k is the LARGEST one whose silhouette stays within 90% of the best and
 * whose centres are still ≥ minGap apart, so every real note gets its own
 * cluster but a single note is never split.
 */
export function autoKmeans1d(xs: ArrayLike<number>, ws: ArrayLike<number>, minGap: number, maxK = MAX_K) {
  const peaks = peaksOf(xs, ws, minGap);
  const top = Math.min(maxK, peaks.length);
  if (top < 2) return { ...kmeans1d(xs, ws, 1, 1), k: 1, score: 0 };
  const runs = [];
  for (let k = 2; k <= top; k++) {
    const run = kmeans1d(xs, ws, k, 1, peaks.slice(0, k));
    const c = [...run.centers].sort((x, y) => x - y);
    let gap = Infinity;
    for (let i = 1; i < c.length; i++) gap = Math.min(gap, c[i] - c[i - 1]);
    runs.push({ ...run, k: c.length, score: silhouette1d(xs, ws, run.assign, run.centers.length), gap });
  }
  const best = Math.max(...runs.map((r) => r.score));
  const ok = runs.filter((r) => r.score >= 0.9 * best && r.gap >= minGap);
  return ok.length ? ok[ok.length - 1] : runs.find((r) => r.score === best)!;
}

/** How many clusters are "strong": at least 1/20 of the strongest cluster's energy. */
export function autoKeep(shares: number[]) {
  const top = Math.max(0, ...shares);
  return Math.max(1, shares.filter((s) => s > 0 && s >= top / 20).length);
}

function quantile(xs: ArrayLike<number>, q: number) {
  const a = Array.from(xs).sort((x, y) => x - y);
  return a.length ? a[Math.floor((a.length - 1) * q)] : 0;
}

/** Pass k = null to choose k automatically (best silhouette). */
export function clusterFrequencies(a: Analysis, k: number | null = null, keep: number | null = null): Clustering {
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
  const run = k === null ? autoKmeans1d(rowIdx, rowW, semitone) : { ...kmeans1d(rowIdx, rowW, k), score: NaN };
  const { centers, assign } = run;
  const silhouette = k === null ? run.score : silhouette1d(rowIdx, rowW, assign, centers.length);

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
