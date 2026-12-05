/**
 * Weighted 1-D clustering methods used to group spectral energy into frequency
 * bands. Every method sees the same input — one point per log-frequency row
 * (xs = row index), weighted by the energy that row holds above the noise
 * threshold (ws) — and returns the same shape, so they can be swapped and
 * compared head-to-head (see scripts/bench).
 *
 *   kmeans        classic k-means: k-means++ random seeding, k by silhouette
 *   kmeans-peaks  k-means seeded from spectral peaks, k by silhouette + 1-semitone gap
 *   gmm           Gaussian mixture fitted with EM, k by BIC
 *   meanshift     Gaussian-kernel mean-shift; clusters = density modes (no k)
 *   dbscan        density-based; dense connected regions, the rest is noise (no k)
 *   agglomerative Ward linkage, bottom-up merges; cut by silhouette + gap rule
 */

export type ClusterMethod = "kmeans" | "kmeans-peaks" | "gmm" | "meanshift" | "dbscan" | "agglomerative";

export const METHODS: { id: ClusterMethod; name: string }[] = [
  { id: "kmeans", name: "K-means (classic)" },
  { id: "kmeans-peaks", name: "K-means (peak-seeded)" },
  { id: "gmm", name: "Gaussian mixture (EM + BIC)" },
  { id: "meanshift", name: "Mean-shift" },
  { id: "dbscan", name: "DBSCAN" },
  { id: "agglomerative", name: "Agglomerative (Ward)" },
];

/** Result of one clustering: centres, row → cluster (−1 = noise), silhouette. */
export interface Run1d {
  centers: number[];
  assign: Int32Array;
  k: number;
  score: number;
}

export const MAX_K = 24;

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
  for (let i = 0; i < xs.length; i++) if (ws[i] > 0 && assign[i] >= 0) idx.push(i); // −1 = noise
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
export function peaksOf(xs: ArrayLike<number>, ws: ArrayLike<number>, minGap: number) {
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
export function autoKmeans1d(xs: ArrayLike<number>, ws: ArrayLike<number>, minGap: number, maxK = MAX_K): Run1d {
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


/** Indices of points that carry weight. */
function active(ws: ArrayLike<number>) {
  const idx: number[] = [];
  for (let i = 0; i < ws.length; i++) if (ws[i] > 0) idx.push(i);
  return idx;
}

/** Smallest distance between neighbouring centres. */
function minGapOf(centers: number[]) {
  const c = [...centers].sort((x, y) => x - y);
  let gap = Infinity;
  for (let i = 1; i < c.length; i++) gap = Math.min(gap, c[i] - c[i - 1]);
  return gap;
}

/** Renumbers clusters 0..k−1 (dropping empty ones) and recomputes weighted centres. */
function finalize(xs: ArrayLike<number>, ws: ArrayLike<number>, assign: Int32Array): Run1d {
  const map = new Map<number, number>();
  const out = new Int32Array(assign.length).fill(-1);
  for (let i = 0; i < assign.length; i++) {
    if (assign[i] < 0 || !(ws[i] > 0)) continue;
    if (!map.has(assign[i])) map.set(assign[i], map.size);
    out[i] = map.get(assign[i])!;
  }
  const k = map.size;
  const sum = new Float64Array(k);
  const wsum = new Float64Array(k);
  for (let i = 0; i < out.length; i++) {
    if (out[i] < 0) continue;
    sum[out[i]] += xs[i] * ws[i];
    wsum[out[i]] += ws[i];
  }
  const centers = Array.from(sum, (s, c) => s / (wsum[c] || 1));
  // Rows with no weight still get their nearest centre so bands stay contiguous.
  for (let i = 0; i < out.length; i++) {
    if (out[i] >= 0 || ws[i] > 0 || !k) continue;
    let bc = 0;
    for (let c = 1; c < k; c++) if (Math.abs(xs[i] - centers[c]) < Math.abs(xs[i] - centers[bc])) bc = c;
    out[i] = bc;
  }
  return { centers, assign: out, k, score: k > 1 ? silhouette1d(xs, ws, out, k) : 0 };
}

/**
 * Model selection shared by the k-based methods: the LARGEST k whose silhouette
 * is within 90% of the best and whose centres are ≥ minGap apart.
 */
function pickBySilhouette(runs: Run1d[], minGap: number) {
  if (!runs.length) return null;
  runs = [...runs].sort((x, y) => x.k - y.k);
  const best = Math.max(...runs.map((r) => r.score));
  const ok = runs.filter((r) => r.score >= 0.9 * best && minGapOf(r.centers) >= minGap);
  return ok.length ? ok[ok.length - 1] : runs.find((r) => r.score === best)!;
}

/** Classic k-means: k-means++ seeding (random), k = 2..maxK chosen by best silhouette. */
export function kmeansClassic(xs: ArrayLike<number>, ws: ArrayLike<number>, maxK = MAX_K): Run1d {
  const top = Math.min(maxK, active(ws).length);
  if (top < 2) return finalize(xs, ws, new Int32Array(xs.length));
  let best: Run1d | null = null;
  for (let k = 2; k <= top; k++) {
    const run = finalize(xs, ws, kmeans1d(xs, ws, k, 3).assign);
    if (!best || run.score > best.score) best = run;
  }
  return best!;
}

/**
 * Gaussian mixture fitted by EM (weighted), seeded from the strongest spectral
 * peaks, with a variance floor. k is chosen by BIC, treating the energy as
 * `nEff` pseudo-observations.
 */
export function gmm1d(xs: ArrayLike<number>, ws: ArrayLike<number>, minGap: number, maxK = MAX_K, nEff = 2000): Run1d {
  const idx = active(ws);
  const W = idx.reduce((s, i) => s + ws[i], 0);
  if (idx.length < 2 || W <= 0) return finalize(xs, ws, new Int32Array(xs.length));
  const peaks = peaksOf(xs, ws, minGap);
  const top = Math.min(maxK, Math.max(1, peaks.length));
  const varFloor = (minGap / 4) ** 2;
  let best: { bic: number; assign: Int32Array } | null = null;

  for (let k = 1; k <= top; k++) {
    const mu = peaks.slice(0, k);
    while (mu.length < k) mu.push(xs[idx[Math.floor((mu.length / k) * idx.length)]]);
    const vr = mu.map(() => (minGap * 2) ** 2);
    const pi = mu.map(() => 1 / k);
    const resp = new Float64Array(idx.length * k);
    let ll = -Infinity;
    for (let iter = 0; iter < 200; iter++) {
      // E-step
      let newLl = 0;
      idx.forEach((i, n) => {
        let tot = 0;
        for (let c = 0; c < k; c++) {
          const p = (pi[c] / Math.sqrt(2 * Math.PI * vr[c])) * Math.exp(-((xs[i] - mu[c]) ** 2) / (2 * vr[c]));
          resp[n * k + c] = p;
          tot += p;
        }
        tot = tot || 1e-300;
        for (let c = 0; c < k; c++) resp[n * k + c] /= tot;
        newLl += (ws[i] / W) * Math.log(tot);
      });
      // M-step
      for (let c = 0; c < k; c++) {
        let rw = 0;
        let m = 0;
        idx.forEach((i, n) => {
          const r = resp[n * k + c] * ws[i];
          rw += r;
          m += r * xs[i];
        });
        if (rw <= 1e-12) continue;
        mu[c] = m / rw;
        let v = 0;
        idx.forEach((i, n) => (v += resp[n * k + c] * ws[i] * (xs[i] - mu[c]) ** 2));
        vr[c] = Math.max(varFloor, v / rw);
        pi[c] = rw / W;
      }
      if (Math.abs(newLl - ll) < 1e-7) break;
      ll = newLl;
    }
    const bic = -2 * nEff * ll + (3 * k - 1) * Math.log(nEff);
    if (!best || bic < best.bic) {
      const assign = new Int32Array(xs.length).fill(-1);
      idx.forEach((i, n) => {
        let bc = 0;
        for (let c = 1; c < k; c++) if (resp[n * k + c] > resp[n * k + bc]) bc = c;
        assign[i] = bc;
      });
      best = { bic, assign };
    }
  }
  return finalize(xs, ws, best!.assign);
}

/**
 * Mean-shift with a Gaussian kernel of width `bandwidth` (rows): every point
 * climbs the weighted density to its mode; points reaching the same mode form
 * one cluster. The number of clusters falls out of the density itself.
 */
export function meanShift1d(xs: ArrayLike<number>, ws: ArrayLike<number>, bandwidth: number): Run1d {
  const idx = active(ws);
  const modes: number[] = [];
  const assign = new Int32Array(xs.length).fill(-1);
  const h2 = 2 * bandwidth * bandwidth;
  const reach = 4 * bandwidth;
  for (const i of idx) {
    let x = xs[i];
    for (let iter = 0; iter < 100; iter++) {
      let num = 0;
      let den = 0;
      for (const j of idx) {
        const d = xs[j] - x;
        if (Math.abs(d) > reach) continue;
        const k = ws[j] * Math.exp(-(d * d) / h2);
        num += k * xs[j];
        den += k;
      }
      const nx = den > 0 ? num / den : x;
      if (Math.abs(nx - x) < 1e-3) {
        x = nx;
        break;
      }
      x = nx;
    }
    let m = modes.findIndex((mo) => Math.abs(mo - x) < bandwidth / 2);
    if (m < 0) {
      modes.push(x);
      m = modes.length - 1;
    }
    assign[i] = m;
  }
  return finalize(xs, ws, assign);
}

/**
 * DBSCAN on the weighted rows: a row is a core point when the energy within
 * ±eps rows reaches `minFrac` of the densest neighbourhood. Core rows within
 * eps of each other are connected; border rows join a neighbouring core; the
 * rest is noise (−1).
 */
export function dbscan1d(xs: ArrayLike<number>, ws: ArrayLike<number>, eps: number, minFrac = 0.04): Run1d {
  const n = xs.length;
  const dens = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) if (Math.abs(xs[i] - xs[j]) <= eps) dens[i] += ws[j];
  }
  const minW = minFrac * Math.max(...dens);
  const core = Array.from(dens, (d, i) => d >= minW && ws[i] > 0);
  const assign = new Int32Array(n).fill(-1);
  let c = -1;
  for (let i = 0; i < n; i++) {
    if (!core[i] || assign[i] >= 0) continue;
    c++;
    const stack = [i];
    assign[i] = c;
    while (stack.length) {
      const p = stack.pop()!;
      for (let j = 0; j < n; j++) {
        if (assign[j] >= 0 || Math.abs(xs[j] - xs[p]) > eps || !(ws[j] > 0)) continue;
        assign[j] = c;
        if (core[j]) stack.push(j);
      }
    }
  }
  return finalize(xs, ws, assign);
}

/**
 * Agglomerative clustering with Ward linkage: start with every active row as its
 * own cluster and repeatedly merge the pair of NEIGHBOURING clusters whose merge
 * adds the least within-cluster variance. Every k along the way is a candidate;
 * the cut uses the same silhouette + 1-semitone-gap rule as kmeans-peaks.
 */
export function agglomerative1d(xs: ArrayLike<number>, ws: ArrayLike<number>, minGap: number, maxK = MAX_K): Run1d {
  const idx = active(ws).sort((a, b) => xs[a] - xs[b]);
  if (idx.length < 2) return finalize(xs, ws, new Int32Array(xs.length));
  type Node = { w: number; mu: number; members: number[] };
  let nodes: Node[] = idx.map((i) => ({ w: ws[i], mu: xs[i], members: [i] }));
  const runs: Run1d[] = [];
  const snapshot = () => {
    const assign = new Int32Array(xs.length).fill(-1);
    nodes.forEach((nd, c) => nd.members.forEach((i) => (assign[i] = c)));
    return finalize(xs, ws, assign);
  };
  while (nodes.length > 2) {
    let bi = 0;
    let bd = Infinity;
    for (let i = 0; i + 1 < nodes.length; i++) {
      const a = nodes[i];
      const b = nodes[i + 1];
      const d = ((a.w * b.w) / (a.w + b.w)) * (a.mu - b.mu) ** 2;
      if (d < bd) {
        bd = d;
        bi = i;
      }
    }
    const a = nodes[bi];
    const b = nodes[bi + 1];
    const w = a.w + b.w;
    const merged = { w, mu: (a.w * a.mu + b.w * b.mu) / w, members: [...a.members, ...b.members] };
    nodes = [...nodes.slice(0, bi), merged, ...nodes.slice(bi + 2)];
    if (nodes.length <= maxK) runs.push(snapshot());
  }
  return pickBySilhouette(runs, minGap) ?? snapshot();
}

/** Runs one clustering method on weighted log-frequency rows. `semitone` = rows per semitone. */
export function runMethod(method: ClusterMethod, xs: ArrayLike<number>, ws: ArrayLike<number>, semitone: number): Run1d {
  switch (method) {
    case "kmeans":
      return kmeansClassic(xs, ws);
    case "kmeans-peaks":
      return finalize(xs, ws, autoKmeans1d(xs, ws, semitone).assign);
    case "gmm":
      return gmm1d(xs, ws, semitone);
    case "meanshift":
      return meanShift1d(xs, ws, semitone * 0.6);
    case "dbscan":
      return dbscan1d(xs, ws, semitone * 0.5);
    case "agglomerative":
      return agglomerative1d(xs, ws, semitone);
  }
}
