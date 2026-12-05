/**
 * Benchmark + A/B test of the frequency-clustering methods.
 *
 *   npm run bench
 *
 * Generates labelled synthetic tracks (the exact partial frequencies and the
 * key are known), runs the app's own analysis once per track, then runs every
 * clustering method on that same input and scores it:
 *
 *   precision   kept clusters that sit within ±50 cents of a real partial
 *   recall      real partials that got a cluster within ±50 cents
 *   F1          harmonic mean of the two (primary metric)
 *   eRecall     recall weighted by partial energy
 *   cents       mean |error| of matched cluster centres, in cents
 *   key (old)   key from the clustered energy (Krumhansl profile) == true key
 *
 * Key detection is also A/B tested on its own: the old cluster-based detector
 * vs the frame-chroma detector in tonal.ts, plus key-PATH accuracy on tracks
 * that modulate halfway (fraction of 0.5 s segments in the right key).
 *   ms          clustering time per track
 *
 * A/B: every method is compared with classic k-means (the baseline) and with
 * the best method, track by track (paired): mean ΔF1 with a bootstrap 95% CI,
 * wins / ties / losses, and an exact two-sided sign test.
 *
 * Writes docs/clustering-benchmark.json and docs/clustering-report.md.
 */

import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { performance } from "node:perf_hooks";
import { analyzeBuffer, type Analysis } from "../../components/visualizer/analyze";
import { clusterFrequencies } from "../../components/visualizer/cluster";
import { METHODS, type ClusterMethod } from "../../components/visualizer/cluster1d";
import { labelClusters } from "../../components/visualizer/music";
import { accumulateChroma, estimateKey, keyFromIndex, keyName, keyPath } from "../../components/visualizer/tonal";

export const SR = 44100;
const SEEDS = Number(process.env.SEEDS ?? 16);
const PITCHES = ["C", "C♯", "D", "E♭", "E", "F", "F♯", "G", "A♭", "A", "B♭", "B"];
const MAJOR = [0, 2, 4, 5, 7, 9, 11];
const MINOR = [0, 2, 3, 5, 7, 8, 10];

function rng(seed: number) {
  return () => {
    seed |= 0;
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const midiHz = (m: number) => 440 * Math.pow(2, (m - 69) / 12);
const cents = (a: number, b: number) => 1200 * Math.log2(a / b);

interface Partial {
  hz: number;
  amp: number;
  t0: number;
  t1: number;
  decay?: number; // 1/s, from each note start
}
interface Track {
  scenario: string;
  seed: number;
  secs: number;
  partials: Partial[];
  noise: number; // white noise amplitude relative to the loudest partial
  drums?: number; // bpm
  clicks?: number; // clicks per second
  key?: string;
  /** Second key from `modulateAt` seconds on (modulation tracks). */
  key2?: string;
  modulateAt?: number;
}

/** Note with harmonics 1..n (amps a, a·r, a·r², …). */
function note(f0: number, amp: number, t0: number, t1: number, n = 3, r = 0.45, decay?: number): Partial[] {
  return Array.from({ length: n }, (_, h) => ({ hz: f0 * (h + 1), amp: amp * Math.pow(r, h), t0, t1, decay }));
}

export function makeTrack(scenario: string, seed: number): Track {
  const R = rng(seed * 7919 + scenario.length * 104729);
  const pick = <T,>(xs: T[]) => xs[Math.floor(R() * xs.length)];
  const secs = 6;
  switch (scenario) {
    case "sparse-tones": {
      const ms: number[] = [];
      const count = 2 + Math.floor(R() * 4);
      while (ms.length < count) {
        const m = 35 + R() * 70; // ~60 Hz .. ~3.5 kHz
        if (ms.every((x) => Math.abs(x - m) >= 2)) ms.push(m);
      }
      const partials = ms.map((m) => ({ hz: midiHz(m), amp: Math.pow(10, (-R() * 18) / 20), t0: 0, t1: secs }));
      return { scenario, seed, secs, partials, noise: 0.1 + R() * 0.5 };
    }
    case "close-tones": {
      const base = 55 + R() * 30;
      const ms = [base];
      const count = 2 + Math.floor(R() * 2);
      while (ms.length < count) ms.push(ms[ms.length - 1] + 1 + Math.floor(R() * 3));
      const partials = ms.map((m) => ({ hz: midiHz(m), amp: 0.5 + R() * 0.5, t0: 0, t1: secs }));
      return { scenario, seed, secs, partials, noise: 0.1 + R() * 0.3 };
    }
    case "progression":
    case "modulation": {
      // I–IV–V–I cadence (harmonic-minor V in minor keys); "modulation" plays a
      // second cadence in a different key for the second half.
      const cadence = (tonic: number, minor: boolean, start: number, len: number) => {
        const sc = minor ? MINOR : MAJOR;
        const deg = (d: number) => sc[d % 7] + 12 * Math.floor(d / 7) + (minor && d % 7 === 6 ? 1 : 0);
        const seg = len / 4;
        const out: Partial[] = [];
        [0, 3, 4, 0].forEach((root, i) => {
          const t0 = start + i * seg;
          for (const d of [root, root + 2, root + 4]) out.push(...note(midiHz(60 + tonic + deg(d)), 0.35, t0, t0 + seg));
          out.push(...note(midiHz(36 + tonic + deg(root)), 0.5, t0, t0 + seg, 2));
        });
        return out;
      };
      const tonic = Math.floor(R() * 12);
      const minor = R() < 0.5;
      const key = `${PITCHES[tonic]} ${minor ? "minor" : "major"}`;
      if (scenario === "progression") {
        return { scenario, seed, secs, partials: cadence(tonic, minor, 0, secs), noise: 0.05 + R() * 0.2, key };
      }
      const tonic2 = (tonic + pick([2, 5, 7, 9, 3])) % 12;
      const minor2 = R() < 0.5;
      return {
        scenario,
        seed,
        secs: 12,
        partials: [...cadence(tonic, minor, 0, 6), ...cadence(tonic2, minor2, 6, 6)],
        noise: 0.05 + R() * 0.15,
        key,
        key2: `${PITCHES[tonic2]} ${minor2 ? "minor" : "major"}`,
        modulateAt: 6,
      };
    }
    case "melody-drums": {
      const tonic = Math.floor(R() * 12);
      const minor = R() < 0.5;
      const sc = minor ? MINOR : MAJOR;
      const partials: Partial[] = [];
      const steps = 12;
      const dur = secs / steps;
      for (let i = 0; i < steps; i++) {
        const d = i === 0 || i === steps - 1 ? 0 : pick([0, 1, 2, 3, 4, 5, 6, 2, 4]);
        partials.push(...note(midiHz(60 + tonic + sc[d] + (tonic < 4 ? 12 : 0)), 0.4, i * dur, (i + 1) * dur, 3, 0.4));
      }
      partials.push(...note(midiHz(36 + tonic), 0.5, 0, secs / 2, 2));
      partials.push(...note(midiHz(36 + tonic + 7), 0.5, secs / 2, secs, 2));
      return { scenario, seed, secs, partials, noise: 0.03, drums: 100 + Math.floor(R() * 40), key: `${PITCHES[tonic]} ${minor ? "minor" : "major"}` };
    }
    case "dense-chord": {
      const root = 48 + Math.floor(R() * 12);
      const shape = pick([[0, 4, 7, 11], [0, 3, 7, 10], [0, 4, 7, 14], [0, 5, 7, 12]]);
      const partials = shape.flatMap((iv) => note(midiHz(root + iv), 0.4, 0, secs, 5, 0.6, 0.15));
      return { scenario, seed, secs, partials, noise: 0.08 + R() * 0.15 };
    }
    default: {
      // "noisy-single": one tone buried in noise and clicks
      const partials = [{ hz: midiHz(45 + R() * 50), amp: 1, t0: 0, t1: secs }];
      return { scenario: "noisy-single", seed, secs, partials, noise: 0.6 + R() * 0.8, clicks: 2 + R() * 4 };
    }
  }
}

export function render(t: Track): Float32Array {
  const n = Math.round(t.secs * SR);
  const out = new Float32Array(n);
  const R = rng(t.seed * 31 + 7);
  const maxAmp = Math.max(...t.partials.map((p) => p.amp));
  for (const p of t.partials) {
    const ph = R() * 2 * Math.PI;
    const i0 = Math.round(p.t0 * SR);
    const i1 = Math.min(n, Math.round(p.t1 * SR));
    const fade = Math.round(0.01 * SR);
    for (let i = i0; i < i1; i++) {
      const env = Math.min(1, (i - i0) / fade, (i1 - i) / fade) * (p.decay ? Math.exp(-p.decay * ((i - i0) / SR)) : 1);
      out[i] += p.amp * env * Math.sin(ph + (2 * Math.PI * p.hz * i) / SR);
    }
  }
  let prev = 0;
  for (let i = 0; i < n; i++) out[i] += t.noise * maxAmp * 0.3 * (R() * 2 - 1);
  if (t.clicks) for (let i = 0; i < n; i++) if (R() < t.clicks / SR) out[i] += 2 * maxAmp;
  if (t.drums) {
    const beat = 60 / t.drums;
    for (let i = 0; i < n; i++) {
      const s = i / SR;
      const bi = Math.floor(s / beat);
      const bt = s - bi * beat;
      out[i] += 0.8 * maxAmp * Math.exp(-bt * 25) * Math.sin(2 * Math.PI * (50 + 80 * Math.exp(-bt * 30)) * bt);
      if (bi % 2 === 1) out[i] += 0.3 * maxAmp * Math.exp(-bt * 18) * (R() * 2 - 1);
      const e = s % (beat / 2);
      const nz = R() * 2 - 1;
      out[i] += 0.25 * maxAmp * Math.exp(-e * 60) * (nz - prev);
      prev = nz;
    }
  }
  let peak = 0;
  for (let i = 0; i < n; i++) peak = Math.max(peak, Math.abs(out[i]));
  for (let i = 0; i < n; i++) out[i] *= 0.9 / (peak || 1);
  return out;
}

/** Distinct partial frequencies (merged within 50 cents) at most 24 dB below the strongest. */
export function truthOf(t: Track) {
  const eff = t.partials
    .filter((p) => p.hz >= 40 && p.hz <= 16000 && p.t1 - p.t0 >= 0.3)
    .map((p) => {
      const d = p.t1 - p.t0;
      const avg = p.decay ? (1 - Math.exp(-p.decay * d)) / (p.decay * d) : 1;
      return { hz: p.hz, amp: p.amp * avg };
    })
    .sort((a, b) => b.amp - a.amp);
  const top = eff[0]?.amp ?? 1;
  const out: { hz: number; amp: number }[] = [];
  for (const p of eff) {
    if (p.amp < top * Math.pow(10, -24 / 20)) continue;
    const same = out.find((o) => Math.abs(cents(o.hz, p.hz)) < 50);
    if (same) same.amp = Math.max(same.amp, p.amp);
    else out.push({ ...p });
  }
  return out;
}

/** Greedy nearest matching within ±50 cents. */
function score(found: number[], truth: { hz: number; amp: number }[]) {
  const pairs: { f: number; t: number; c: number }[] = [];
  found.forEach((hz, f) => truth.forEach((tr, t) => pairs.push({ f, t, c: Math.abs(cents(hz, tr.hz)) })));
  pairs.sort((a, b) => a.c - b.c);
  const usedF = new Set<number>();
  const usedT = new Set<number>();
  let err = 0;
  for (const p of pairs) {
    if (p.c > 50 || usedF.has(p.f) || usedT.has(p.t)) continue;
    usedF.add(p.f);
    usedT.add(p.t);
    err += p.c;
  }
  const tp = usedT.size;
  const precision = found.length ? tp / found.length : 0;
  const recall = truth.length ? tp / truth.length : 0;
  const f1 = precision + recall ? (2 * precision * recall) / (precision + recall) : 0;
  const e2 = truth.reduce((s, t) => s + t.amp ** 2, 0);
  const eRecall = truth.reduce((s, t, i) => s + (usedT.has(i) ? t.amp ** 2 : 0), 0) / (e2 || 1);
  return { precision, recall, f1, eRecall, cents: tp ? err / tp : NaN, found: found.length, truth: truth.length };
}

interface Row {
  track: string;
  scenario: string;
  method: ClusterMethod;
  precision: number;
  recall: number;
  f1: number;
  eRecall: number;
  cents: number;
  found: number;
  truth: number;
  key: boolean | null;
  ms: number;
}

const mean = (xs: number[]) => xs.reduce((s, v) => s + v, 0) / (xs.length || 1);
const finite = (xs: number[]) => xs.filter((x) => Number.isFinite(x));

function binomTwoSided(wins: number, n: number) {
  if (n === 0) return 1;
  const k = Math.min(wins, n - wins);
  let p = 0;
  let c = 1; // C(n, 0)
  for (let i = 0; i <= k; i++) {
    p += c;
    c = (c * (n - i)) / (i + 1);
  }
  return Math.min(1, (2 * p) / Math.pow(2, n));
}

function abTest(rows: Row[], a: ClusterMethod, b: ClusterMethod) {
  const byTrack = (m: ClusterMethod) => new Map(rows.filter((r) => r.method === m).map((r) => [r.track, r.f1]));
  const A = byTrack(a);
  const B = byTrack(b);
  const diffs = [...A.keys()].map((t) => (B.get(t) ?? 0) - (A.get(t) ?? 0));
  const R = rng(12345);
  const boots: number[] = [];
  for (let i = 0; i < 4000; i++) {
    let s = 0;
    for (let j = 0; j < diffs.length; j++) s += diffs[Math.floor(R() * diffs.length)];
    boots.push(s / diffs.length);
  }
  boots.sort((x, y) => x - y);
  const wins = diffs.filter((d) => d > 1e-9).length;
  const losses = diffs.filter((d) => d < -1e-9).length;
  return {
    a,
    b,
    meanDiff: mean(diffs),
    ci: [boots[Math.floor(0.025 * boots.length)], boots[Math.floor(0.975 * boots.length)]] as [number, number],
    wins,
    ties: diffs.length - wins - losses,
    losses,
    p: binomTwoSided(wins, wins + losses),
  };
}

async function main() {
  const scenarios = ["sparse-tones", "close-tones", "progression", "modulation", "melody-drums", "dense-chord", "noisy-single"];
  const rows: Row[] = [];
  const keyRows: { track: string; scenario: string; newKey: boolean | null; pathAcc: number | null }[] = [];
  let done = 0;
  const total = scenarios.length * SEEDS;
  for (const scenario of scenarios) {
    for (let seed = 1; seed <= SEEDS; seed++) {
      const tr = makeTrack(scenario, seed);
      const samples = render(tr);
      const buffer = {
        length: samples.length,
        numberOfChannels: 1,
        sampleRate: SR,
        duration: samples.length / SR,
        getChannelData: () => samples,
      } as unknown as AudioBuffer;
      const a = (await analyzeBuffer(buffer, () => {}, () => false)) as Analysis;
      const truth = truthOf(tr);

      // Tonal detector (independent of clustering): whole-track key + key path.
      const SEG = 0.5;
      const segs: Float64Array[] = [];
      const song = new Float64Array(12);
      for (let f = 0; f < a.frames; f++) {
        const t = f * (a.hopSec ?? 0) + (a.windowSec ?? 0) / 2;
        const si = Math.floor(t / SEG);
        while (segs.length <= si) segs.push(new Float64Array(12));
        accumulateChroma(a.data.subarray(f * a.rows, (f + 1) * a.rows), segs[si]);
      }
      segs.forEach((sg) => sg.forEach((v, i) => (song[i] += v)));
      let pathAcc: number | null = null;
      if (tr.key2 && tr.modulateAt) {
        const path = keyPath(segs);
        let ok = 0;
        let n = 0;
        path.forEach((k, i) => {
          const tMid = (i + 0.5) * SEG;
          if (Math.abs(tMid - tr.modulateAt!) < 1 || tMid > tr.secs) return; // ignore the changeover itself
          n++;
          if (k >= 0 && keyName(keyFromIndex(k)) === (tMid < tr.modulateAt! ? tr.key : tr.key2)) ok++;
        });
        pathAcc = n ? ok / n : 0;
      }
      keyRows.push({
        track: `${scenario}#${seed}`,
        scenario,
        newKey: tr.key && !tr.key2 ? estimateKey(song)?.name === tr.key : null,
        pathAcc,
      });

      for (const { id } of METHODS) {
        const t0 = performance.now();
        const c = clusterFrequencies(a, { method: id });
        const ms = performance.now() - t0;
        const kept = c.clusters.filter((x) => x.kept);
        const s = score(kept.map((x) => x.hz), truth);
        const key = tr.key && !tr.key2 ? labelClusters(kept, c.rowMean).key?.key === tr.key : null;
        rows.push({ track: `${scenario}#${seed}`, scenario, method: id, ...s, key, ms });
      }
      done++;
      process.stdout.write(`\r${done}/${total} tracks`);
    }
  }
  process.stdout.write("\n");

  const summary = METHODS.map(({ id, name }) => {
    const r = rows.filter((x) => x.method === id);
    const keyed = r.filter((x) => x.key !== null);
    const perScenario = Object.fromEntries(
      scenarios.map((sc) => [sc, mean(r.filter((x) => x.scenario === sc).map((x) => x.f1))]),
    );
    return {
      id,
      name,
      f1: mean(r.map((x) => x.f1)),
      precision: mean(r.map((x) => x.precision)),
      recall: mean(r.map((x) => x.recall)),
      eRecall: mean(r.map((x) => x.eRecall)),
      cents: mean(finite(r.map((x) => x.cents))),
      countError: mean(r.map((x) => Math.abs(x.found - x.truth))),
      keyAcc: keyed.length ? keyed.filter((x) => x.key).length / keyed.length : NaN,
      ms: mean(r.map((x) => x.ms)),
      perScenario,
    };
  }).sort((x, y) => y.f1 - x.f1);

  const best = summary[0].id;
  const runnerUp = summary[1].id;
  const vsBaseline = METHODS.filter((m) => m.id !== "kmeans").map((m) => abTest(rows, "kmeans", m.id));
  const vsBest = METHODS.filter((m) => m.id !== best).map((m) => abTest(rows, best, m.id));
  const decisive = abTest(rows, runnerUp, best);

  const keyed = keyRows.filter((k) => k.newKey !== null);
  const paths = keyRows.filter((k) => k.pathAcc !== null);
  const keyDetection = {
    oldByMethod: Object.fromEntries(summary.map((s) => [s.id, s.keyAcc])),
    newAcc: keyed.filter((k) => k.newKey).length / (keyed.length || 1),
    keyedTracks: keyed.length,
    pathAcc: mean(paths.map((p) => p.pathAcc!)),
    pathTracks: paths.length,
  };

  const result = {
    generated: new Date().toISOString(),
    keyDetection,
    keyRows,
    tracks: total,
    seedsPerScenario: SEEDS,
    scenarios,
    summary,
    best,
    decisive,
    vsBaseline,
    vsBest,
    rows,
  };
  const dir = join(process.cwd(), "docs");
  mkdirSync(dir, { recursive: true });
  writeFileSync(join(dir, "clustering-benchmark.json"), JSON.stringify(result, null, 1));

  const pct = (x: number) => (Number.isFinite(x) ? `${(x * 100).toFixed(1)}%` : "—");
  const sgn = (x: number) => `${x >= 0 ? "+" : ""}${(x * 100).toFixed(1)}`;
  const nameOf = (id: string) => METHODS.find((m) => m.id === id)!.name;
  const md = [
    "# Frequency clustering — benchmark & A/B report",
    "",
    `${total} labelled synthetic tracks (${SEEDS} per scenario × ${scenarios.length} scenarios). Generated by \`npm run bench\`.`,
    "",
    `**Selected method: ${nameOf(best)}** (highest mean F1).`,
    `Deciding A/B vs runner-up ${nameOf(runnerUp)}: ΔF1 ${sgn(decisive.meanDiff)} pts, 95% CI [${sgn(decisive.ci[0])}, ${sgn(decisive.ci[1])}], ${decisive.wins}W/${decisive.ties}T/${decisive.losses}L, sign-test p = ${decisive.p.toPrecision(2)}.`,
    "",
    "## Overall",
    "",
    "| Method | F1 | Precision | Recall | Energy recall | Centre error | Count error | Key accuracy | Time |",
    "|---|---|---|---|---|---|---|---|---|",
    ...summary.map(
      (s) =>
        `| ${s.name} | **${pct(s.f1)}** | ${pct(s.precision)} | ${pct(s.recall)} | ${pct(s.eRecall)} | ${s.cents.toFixed(1)} ¢ | ${s.countError.toFixed(2)} | ${pct(s.keyAcc)} | ${s.ms.toFixed(1)} ms |`,
    ),
    "",
    "## F1 by scenario",
    "",
    `| Method | ${scenarios.join(" | ")} |`,
    `|---|${scenarios.map(() => "---").join("|")}|`,
    ...summary.map((s) => `| ${s.name} | ${scenarios.map((sc) => pct(s.perScenario[sc])).join(" | ")} |`),
    "",
    "## A/B vs classic k-means (baseline)",
    "",
    "| Challenger | ΔF1 (pts) | 95% CI | W / T / L | p (sign test) |",
    "|---|---|---|---|---|",
    ...vsBaseline.map(
      (t) => `| ${nameOf(t.b)} | ${sgn(t.meanDiff)} | [${sgn(t.ci[0])}, ${sgn(t.ci[1])}] | ${t.wins} / ${t.ties} / ${t.losses} | ${t.p.toPrecision(2)} |`,
    ),
    "",
    `## A/B vs the selected method (${nameOf(best)})`,
    "",
    "| Challenger | ΔF1 (pts) | 95% CI | W / T / L | p (sign test) |",
    "|---|---|---|---|---|",
    ...vsBest.map(
      (t) => `| ${nameOf(t.b)} | ${sgn(t.meanDiff)} | [${sgn(t.ci[0])}, ${sgn(t.ci[1])}] | ${t.wins} / ${t.ties} / ${t.losses} | ${t.p.toPrecision(2)} |`,
    ),
    "",
    "## Key detection A/B",
    "",
    `Tracks with a known single key: ${keyDetection.keyedTracks}.`,
    "",
    "| Detector | Key accuracy |",
    "|---|---|",
    ...summary.map((s) => `| Old: Krumhansl profile on ${s.name} clusters | ${pct(s.keyAcc)} |`),
    `| **New: frame chroma + Albrecht–Shanahan profile (tonal.ts)** | **${pct(keyDetection.newAcc)}** |`,
    "",
    `Key progression (Viterbi path over 0.5 s segments) on ${keyDetection.pathTracks} tracks that change key halfway: **${pct(keyDetection.pathAcc)}** of segments in the right key (±1 s around the change excluded).`,
    "",
    "Metrics: a kept cluster counts as correct when its centre is within ±50 cents of a real partial (fundamental or overtone at most 24 dB below the strongest). F1 is per track, then averaged. ΔF1 is challenger minus reference, paired per track; CI from 4000 bootstrap resamples.",
    "",
  ].join("\n");
  writeFileSync(join(dir, "clustering-report.md"), md);
  console.log(md);
}

if (require.main === module) main();
