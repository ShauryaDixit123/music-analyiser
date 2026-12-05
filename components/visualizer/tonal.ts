/**
 * Tonal analysis: pitch-class (chroma) profiles, key detection and key
 * progression over time — for the whole song and per instrument.
 *
 *  - Chroma: in every spectrum frame, spectral peaks that stand at least PROM
 *    above the frame's median level are folded onto the 12 pitch classes,
 *    weighted by √prominence. Working frame-by-frame keeps short notes and
 *    gates out broadband noise and drum hits.
 *  - Key: the chroma is correlated with the Albrecht–Shanahan major/minor key
 *    profiles in all 12 transpositions (24 keys); highest correlation wins.
 *    On labelled test tracks this got 80/80 keys right, against far fewer
 *    for the earlier Krumhansl profile on cluster energy (see docs/clustering-report.md).
 *  - Key progression: chroma is summed over a sliding window and decoded with
 *    Viterbi over the 24 keys, with a penalty for changing key, so the path is
 *    stable but follows real modulations.
 */

import { hzAt } from "./analyze";

export const PITCHES = ["C", "C♯", "D", "E♭", "E", "F", "F♯", "G", "A♭", "A", "B♭", "B"];
const MAJOR = [0.238, 0.006, 0.111, 0.006, 0.137, 0.094, 0.016, 0.214, 0.009, 0.08, 0.008, 0.081];
const MINOR = [0.22, 0.006, 0.104, 0.123, 0.019, 0.103, 0.012, 0.214, 0.062, 0.022, 0.061, 0.052];
const MAJOR_SCALE = [0, 2, 4, 5, 7, 9, 11];
const MINOR_SCALE = [0, 2, 3, 5, 7, 8, 10];
/** Minimum peak height above the frame median (0..1 level scale) to count as a note. */
const PROM = 0.15;

export interface Key {
  /** 0..11 */
  tonic: number;
  minor: boolean;
}
export interface KeyEstimate extends Key {
  name: string;
  r: number;
  margin: number;
  runnerUp: string;
}

export const keyIndex = (k: Key) => k.tonic + (k.minor ? 12 : 0);
export const keyFromIndex = (i: number): Key => ({ tonic: i % 12, minor: i >= 12 });
export const keyName = (k: Key) => `${PITCHES[k.tonic]} ${k.minor ? "minor" : "major"}`;
export const keyShort = (k: Key) => `${PITCHES[k.tonic]}${k.minor ? "m" : ""}`;
export const pitchClassOf = (hz: number) => (((Math.round(69 + 12 * Math.log2(hz / 440)) % 12) + 12) % 12);

/** Position on the circle of fifths (0..11), so related keys get related colours. */
export function fifthsPos(k: Key) {
  const majorTonic = k.minor ? (k.tonic + 3) % 12 : k.tonic; // relative major
  return (majorTonic * 7) % 12;
}
/** Colour for a key: hue around the circle of fifths; minor keys darker. */
export function keyColor(k: Key, alpha = 1) {
  return `hsl(${fifthsPos(k) * 30} 70% ${k.minor ? 40 : 55}% / ${alpha})`;
}

function pearson(x: ArrayLike<number>, y: ArrayLike<number>) {
  const n = x.length;
  let mx = 0;
  let my = 0;
  for (let i = 0; i < n; i++) {
    mx += x[i];
    my += y[i];
  }
  mx /= n;
  my /= n;
  let sxy = 0;
  let sxx = 0;
  let syy = 0;
  for (let i = 0; i < n; i++) {
    sxy += (x[i] - mx) * (y[i] - my);
    sxx += (x[i] - mx) ** 2;
    syy += (y[i] - my) ** 2;
  }
  return sxx > 0 && syy > 0 ? sxy / Math.sqrt(sxx * syy) : 0;
}

/** Correlation of a chroma vector with each of the 24 keys (index = keyIndex). */
export function keyScores(chroma: ArrayLike<number>) {
  const out = new Float64Array(24);
  const rot = new Float64Array(12);
  for (let t = 0; t < 12; t++) {
    for (let i = 0; i < 12; i++) rot[i] = MAJOR[(i - t + 12) % 12];
    out[t] = pearson(chroma, rot);
    for (let i = 0; i < 12; i++) rot[i] = MINOR[(i - t + 12) % 12];
    out[t + 12] = pearson(chroma, rot);
  }
  return out;
}

/** Best key for a chroma vector, or null if there isn't enough pitched material. */
export function estimateKey(chroma: ArrayLike<number>): KeyEstimate | null {
  let total = 0;
  let used = 0;
  for (let i = 0; i < 12; i++) total += chroma[i];
  for (let i = 0; i < 12; i++) if (chroma[i] > total * 0.03) used++;
  if (total <= 0 || used < 2) return null;
  const s = keyScores(chroma);
  const order = Array.from(s.keys()).sort((a, b) => s[b] - s[a]);
  const best = keyFromIndex(order[0]);
  return { ...best, name: keyName(best), r: s[order[0]], margin: s[order[0]] - s[order[1]], runnerUp: keyName(keyFromIndex(order[1])) };
}

/**
 * Adds one frame's notes to chroma vectors. `rowToLane` (optional) maps each
 * row to a lane index so per-instrument chroma is collected in the same pass.
 */
export function accumulateChroma(
  frame: ArrayLike<number>,
  song: Float64Array,
  lanes?: { rowToLane: Int16Array; chroma: Float64Array[] },
) {
  const rows = frame.length;
  const sorted = Array.from(frame).sort((a, b) => a - b);
  const med = sorted[rows >> 1] ?? 0;
  const e = (r: number) => (r >= 0 && r < rows ? frame[r] : 0);
  for (let r = 0; r < rows; r++) {
    const v = frame[r];
    if (v - med < PROM || v < e(r - 1) || v <= e(r + 1) || v < e(r - 2) || v <= e(r + 2)) continue;
    const a = e(r - 1);
    const c = e(r + 1);
    const delta = (0.5 * (a - c)) / (a - 2 * v + c || 1);
    const hz = hzAt((r + delta + 0.5) / rows);
    if (hz < 50 || hz > 4200) continue;
    const pc = pitchClassOf(hz);
    const w = Math.sqrt(v - med);
    song[pc] += w;
    if (lanes) {
      const li = lanes.rowToLane[r];
      if (li >= 0) lanes.chroma[li][pc] += w;
    }
  }
}

/**
 * Viterbi key path over a sequence of chroma vectors (one per segment).
 * Each segment's evidence is the chroma summed over ±halfWindow segments.
 * Segments without pitched material get −1.
 */
// Defaults tuned on labelled tracks (scripts/bench): ±5 segments (±2.5 s) and a
// change penalty of 1.5 took key-path accuracy from 92.5% to 99.9%.
export function keyPath(segments: Float64Array[], halfWindow = 5, changePenalty = 1.5) {
  const n = segments.length;
  const path = new Int16Array(n).fill(-1);
  if (!n) return path;
  const win = new Float64Array(12);
  const scores: (Float64Array | null)[] = [];
  for (let i = 0; i < n; i++) {
    win.fill(0);
    for (let j = Math.max(0, i - halfWindow); j <= Math.min(n - 1, i + halfWindow); j++) {
      for (let p = 0; p < 12; p++) win[p] += segments[j][p];
    }
    let own = 0;
    for (let p = 0; p < 12; p++) own += segments[i][p];
    scores.push(own > 0 && estimateKey(win) ? keyScores(win) : null);
  }
  // Viterbi over the segments that have evidence.
  const idx = scores.map((s, i) => (s ? i : -1)).filter((i) => i >= 0);
  if (!idx.length) return path;
  let prev = Float64Array.from(scores[idx[0]]!);
  const back: Int8Array[] = [];
  for (let t = 1; t < idx.length; t++) {
    const s = scores[idx[t]]!;
    const cur = new Float64Array(24);
    const bp = new Int8Array(24);
    let bestPrev = 0;
    for (let k = 1; k < 24; k++) if (prev[k] > prev[bestPrev]) bestPrev = k;
    for (let k = 0; k < 24; k++) {
      const stay = prev[k];
      const move = prev[bestPrev] - changePenalty;
      if (stay >= move) {
        cur[k] = stay + s[k];
        bp[k] = k;
      } else {
        cur[k] = move + s[k];
        bp[k] = bestPrev;
      }
    }
    back.push(bp);
    prev = cur;
  }
  let k = 0;
  for (let j = 1; j < 24; j++) if (prev[j] > prev[k]) k = j;
  for (let t = idx.length - 1; t >= 0; t--) {
    path[idx[t]] = k;
    if (t > 0) k = back[t - 1][k];
  }
  return path;
}

const DEGREE_NAMES = ["tonic", "supertonic", "mediant", "subdominant", "dominant", "submediant", "leading tone"];
const ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII"];

/** How a pitch class relates to a key: scale degree, function, and whether it belongs to the key. */
export function degreeIn(pc: number, key: Key) {
  const iv = (pc - key.tonic + 12) % 12;
  const scale = key.minor ? MINOR_SCALE : MAJOR_SCALE;
  const d = scale.indexOf(iv);
  if (d >= 0) {
    const fn = key.minor && d === 6 ? "subtonic" : DEGREE_NAMES[d];
    return { inKey: true, degree: d + 1, roman: ROMAN[d], label: `${d + 1} · ${fn}` };
  }
  // Chromatic note: name it relative to the nearest scale degree.
  const below = scale.filter((x) => x < iv).length - 1;
  return { inKey: false, degree: null, roman: null, label: `♯${below + 1} · outside the key` };
}

/** Major and minor keys whose scale contains this pitch class. */
export function keysContaining(pc: number) {
  const out: Key[] = [];
  for (let t = 0; t < 12; t++) {
    if (MAJOR_SCALE.includes((pc - t + 12) % 12)) out.push({ tonic: t, minor: false });
    if (MINOR_SCALE.includes((pc - t + 12) % 12)) out.push({ tonic: t, minor: true });
  }
  return out;
}
