/**
 * Musical labelling of k-means frequency clusters:
 *  - harmonic grouping: a cluster at ~n× a lower cluster's frequency is treated
 *    as an overtone of that note rather than a separate note;
 *  - instrument matching: each fundamental is compared against the playable
 *    range (and timbre) of common instruments;
 *  - key detection: Krumhansl–Schmuckler — the pitch-class energy profile is
 *    correlated with the 24 major/minor key profiles.
 *
 * This is range matching, not timbre recognition: several instruments share
 * the same range, so the result is a ranked list of plausible candidates.
 */

import { hzAt, noteName } from "./analyze";
import type { FreqCluster } from "./cluster";

export type Timbre = "pure" | "harmonic" | "percussive" | "noise";

export interface Instrument {
  name: string;
  /** Range of the fundamental (lowest → highest playable note), Hz. */
  lo: number;
  hi: number;
  /** Typical spectrum of one note. */
  timbre: Timbre;
}

/**
 * Fundamental ranges of common instruments and voices (standard orchestration
 * ranges, rounded to the nearest note frequency). Percussion uses the band
 * where most of its energy sits.
 */
export const INSTRUMENTS: Instrument[] = [
  // Strings
  { name: "Double bass", lo: 41, hi: 247, timbre: "harmonic" },
  { name: "Cello", lo: 65, hi: 988, timbre: "harmonic" },
  { name: "Viola", lo: 131, hi: 1175, timbre: "harmonic" },
  { name: "Violin", lo: 196, hi: 3520, timbre: "harmonic" },
  { name: "Harp", lo: 31, hi: 3322, timbre: "harmonic" },
  // Plucked / keys
  { name: "Bass guitar", lo: 41, hi: 392, timbre: "harmonic" },
  { name: "Guitar", lo: 82, hi: 1319, timbre: "harmonic" },
  { name: "Piano", lo: 27.5, hi: 4186, timbre: "harmonic" },
  { name: "Synth / sine", lo: 20, hi: 20000, timbre: "pure" },
  // Voice
  { name: "Male voice", lo: 82, hi: 523, timbre: "harmonic" },
  { name: "Female voice", lo: 165, hi: 1047, timbre: "harmonic" },
  // Woodwind
  { name: "Flute", lo: 262, hi: 2093, timbre: "pure" },
  { name: "Piccolo", lo: 587, hi: 4186, timbre: "pure" },
  { name: "Whistle", lo: 500, hi: 3000, timbre: "pure" },
  { name: "Oboe", lo: 233, hi: 1397, timbre: "harmonic" },
  { name: "Clarinet", lo: 147, hi: 1568, timbre: "harmonic" },
  { name: "Saxophone", lo: 104, hi: 880, timbre: "harmonic" },
  { name: "Bassoon", lo: 58, hi: 622, timbre: "harmonic" },
  // Brass
  { name: "Trumpet", lo: 165, hi: 988, timbre: "harmonic" },
  { name: "French horn", lo: 62, hi: 698, timbre: "harmonic" },
  { name: "Trombone", lo: 82, hi: 523, timbre: "harmonic" },
  { name: "Tuba", lo: 41, hi: 349, timbre: "harmonic" },
  // Percussion (energy band)
  { name: "Kick drum", lo: 40, hi: 120, timbre: "percussive" },
  { name: "Snare drum", lo: 150, hi: 300, timbre: "percussive" },
  { name: "Hi-hat / cymbals", lo: 3000, hi: 16000, timbre: "noise" },
];

export interface NoteLabel {
  /** Index into the kept-cluster list this label belongs to. */
  index: number;
  hz: number;
  note: string;
  share: number;
  /** If this cluster is an overtone, the index of its fundamental. */
  harmonicOf: number | null;
  harmonicNumber: number | null;
  timbre: Timbre;
  /** Best-matching instruments for this cluster, most likely first. */
  instruments: string[];
}

export interface InstrumentScore {
  name: string;
  /** 0..1, share of the explained energy. */
  score: number;
}

export interface KeyResult {
  key: string;
  /** Pearson correlation with the key profile (−1..1). */
  r: number;
  /** Gap to the runner-up key; small = ambiguous. */
  margin: number;
  runnerUp: string;
  chroma: number[];
}

export interface MusicLabels {
  notes: NoteLabel[];
  instruments: InstrumentScore[];
  key: KeyResult | null;
}

const PITCHES = ["C", "C♯", "D", "E♭", "E", "F", "F♯", "G", "A♭", "A", "B♭", "B"];
// Krumhansl–Kessler key profiles.
const MAJOR = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88];
const MINOR = [6.33, 2.68, 3.52, 5.38, 2.6, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17];

function pearson(x: number[], y: number[]) {
  const n = x.length;
  const mx = x.reduce((s, v) => s + v, 0) / n;
  const my = y.reduce((s, v) => s + v, 0) / n;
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

/** Overtones rise and fall with their fundamental; independent notes don't. */
function envelopesMatch(a: Float32Array, b: Float32Array) {
  if (a.length < 4) return true; // too short to tell
  return pearson(Array.from(a), Array.from(b)) > 0.6;
}

function pitchClass(hz: number) {
  return (((Math.round(69 + 12 * Math.log2(hz / 440)) % 12) + 12) % 12);
}

/** Key from a log-frequency energy profile (row 0 = lowest frequency). */
export function detectKey(rowEnergy: ArrayLike<number>): KeyResult | null {
  const rows = rowEnergy.length;
  // One contribution per spectral peak (≈ one per note), not per row: a low
  // note smears over several rows/semitones and would blur the pitch classes.
  // √energy so a loud bass note doesn't outvote the rest of the harmony.
  const e = (r: number) => (r >= 0 && r < rows ? rowEnergy[r] : 0);
  let maxE = 0;
  for (let r = 0; r < rows; r++) maxE = Math.max(maxE, rowEnergy[r]);
  const chroma = new Array(12).fill(0);
  for (let r = 0; r < rows; r++) {
    const v = rowEnergy[r];
    if (v <= 0.03 * maxE || v < e(r - 1) || v <= e(r + 1) || v < e(r - 2) || v <= e(r + 2)) continue;
    const a = e(r - 1);
    const c = e(r + 1);
    const delta = (0.5 * (a - c)) / (a - 2 * v + c || 1); // parabolic peak refinement
    const hz = hzAt((r + delta + 0.5) / rows);
    if (hz < 50 || hz > 4200) continue; // outside the range where pitch is musical
    chroma[pitchClass(hz)] += Math.sqrt(v);
  }
  const total = chroma.reduce((s, v) => s + v, 0);
  if (total <= 0 || chroma.filter((v) => v > total * 0.03).length < 2) return null;

  const scores: { key: string; r: number }[] = [];
  for (let tonic = 0; tonic < 12; tonic++) {
    const rot = (p: number[]) => p.map((_, i) => p[(i - tonic + 12) % 12]);
    scores.push({ key: `${PITCHES[tonic]} major`, r: pearson(chroma, rot(MAJOR)) });
    scores.push({ key: `${PITCHES[tonic]} minor`, r: pearson(chroma, rot(MINOR)) });
  }
  scores.sort((a, b) => b.r - a.r);
  return {
    key: scores[0].key,
    r: scores[0].r,
    margin: scores[0].r - scores[1].r,
    runnerUp: scores[1].key,
    chroma: chroma.map((v) => v / total),
  };
}

/** Labels the kept clusters with notes, overtones and instrument candidates, and finds the key. */
export function labelClusters(kept: FreqCluster[], rowEnergy: ArrayLike<number>): MusicLabels {
  const sorted = kept.map((c, index) => ({ c, index })).sort((a, b) => a.c.hz - b.c.hz);

  // 1. Overtones: within 3% of an integer multiple (2..8) of a lower cluster AND
  //    loudness over time moves with it (a chord on a bass note isn't an overtone).
  const harmonicOf = new Map<number, { of: number; n: number }>();
  for (let i = 0; i < sorted.length; i++) {
    for (let j = 0; j < i; j++) {
      const lo = sorted[j];
      if (harmonicOf.has(lo.index)) continue; // only attach to fundamentals
      const ratio = sorted[i].c.hz / lo.c.hz;
      const n = Math.round(ratio);
      if (n >= 2 && n <= 8 && Math.abs(ratio / n - 1) < 0.03 && envelopesMatch(sorted[i].c.envelope, lo.c.envelope)) {
        harmonicOf.set(sorted[i].index, { of: lo.index, n });
        break;
      }
    }
  }
  const overtoneCount = new Map<number, number>();
  for (const { of } of harmonicOf.values()) overtoneCount.set(of, (overtoneCount.get(of) ?? 0) + 1);

  // 2. Timbre of each fundamental: wide bands are noise/percussion; overtones mean a harmonic instrument.
  const timbreOf = (c: FreqCluster, index: number): Timbre => {
    const widthSemis = 12 * Math.log2(c.hiHz / c.loHz);
    if (widthSemis > 8 && c.hz > 2500) return "noise";
    if (widthSemis > 8 && c.hz < 320) return "percussive";
    return (overtoneCount.get(index) ?? 0) > 0 ? "harmonic" : "pure";
  };

  // 3. Instrument candidates per fundamental. Narrow-range instruments are more
  //    specific, so a match counts more (1 / octaves of range); timbre match ×2.
  const instScore = new Map<string, number>();
  const notes: NoteLabel[] = kept.map((c, index) => {
    const h = harmonicOf.get(index);
    const timbre = h ? "harmonic" : timbreOf(c, index);
    let instruments: string[] = [];
    if (!h) {
      const ranked = INSTRUMENTS.filter((ins) => c.hz >= ins.lo * 0.97 && c.hz <= ins.hi * 1.03)
        .map((ins) => {
          const specificity = 1 / Math.log2(ins.hi / ins.lo);
          const timbreFit = ins.timbre === timbre ? 2 : timbre === "noise" || timbre === "percussive" || ins.timbre === "noise" || ins.timbre === "percussive" ? 0.1 : 0.6;
          return { name: ins.name, s: specificity * timbreFit };
        })
        .sort((a, b) => b.s - a.s);
      instruments = ranked.slice(0, 3).map((x) => x.name);
      // A note's energy includes its overtones.
      let energy = c.share;
      for (const [i, hh] of harmonicOf) if (hh.of === index) energy += kept[i].share;
      const norm = ranked.reduce((s, x) => s + x.s, 0) || 1;
      for (const x of ranked) instScore.set(x.name, (instScore.get(x.name) ?? 0) + (energy * x.s) / norm);
    }
    return {
      index,
      hz: c.hz,
      note: noteName(c.hz),
      share: c.share,
      harmonicOf: h?.of ?? null,
      harmonicNumber: h?.n ?? null,
      timbre,
      instruments,
    };
  });

  const totalScore = [...instScore.values()].reduce((s, v) => s + v, 0) || 1;
  const instruments = [...instScore]
    .map(([name, v]) => ({ name, score: v / totalScore }))
    .sort((a, b) => b.score - a.score)
    .slice(0, 5);

  // Key from fundamentals only: a 3rd harmonic is a perfect fifth up and would
  // pull the estimate toward the dominant key.
  const keyEnergy = Float64Array.from(rowEnergy);
  for (const i of harmonicOf.keys()) keyEnergy.fill(0, kept[i].rowLo, kept[i].rowHi + 1);
  return { notes, instruments, key: detectKey(keyEnergy) };
}
