/**
 * Instrument timeline: per-frame activity of every instrument lane, kept for
 * the whole session, plus a step-sequencer view of it.
 *
 *  - Drum lanes (Kick, Snare, Hi-hat) come from onsets: the positive jump in
 *    loudness of the band where each drum lives. The k-means clean-up removes
 *    broadband hits on purpose, so drums are measured on the raw spectrum.
 *  - Instrument lanes come from the labelled k-means clusters: the loudness of
 *    each cluster's band, summed per instrument label (overtones go to the
 *    instrument of their fundamental).
 *  - Tempo: autocorrelation of the spectral-flux onset curve, 70–180 BPM.
 *    One step = one 16th note.
 *  - Tonality: every frame's notes are folded into 12 pitch classes, summed per
 *    SEG-second segment, for the whole mix and per instrument (using that
 *    instrument's cluster bands). Key paths come from tonal.ts.
 */

import { logPos, ROWS, type Analysis } from "./analyze";
import type { Clustering, FreqCluster } from "./cluster";
import type { MusicLabels } from "./music";
import { palette } from "./theme";
import { accumulateChroma, estimateKey, keyPath } from "./tonal";

/** Length of one tonal segment, seconds. */
export const SEG = 0.5;

export type LaneKind = "drum" | "tonal";

export interface Lane {
  name: string;
  kind: LaneKind;
  hue: number;
  /** Frequency used to order tonal lanes low → high. */
  hz: number;
  values: number[];
  peak: number;
  /** Robust full-scale level (high percentile), refreshed as values arrive. */
  scale: number;
  scaleAt: number;
}

export interface TonalLevel {
  name: string;
  hz: number;
  level: number;
}

/** A band of rows feeding one instrument lane. */
export interface LaneBand {
  name: string;
  hz: number;
  rowLo: number;
  rowHi: number;
}

const rowOf = (hz: number) => Math.max(0, Math.min(ROWS - 1, Math.floor(logPos(hz) * ROWS)));
/**
 * Drum bands. A hit = a sudden jump in every band listed for that drum (the
 * smallest jump counts), so a snare needs both its body and its crack.
 * `minus` bands are subtracted: a hi-hat is a jump in the highs that is NOT
 * matched by a jump in the mids (a snare's noise is flat, a hi-hat's is bright).
 */
const DRUMS: { name: string; bands: number[][]; minus?: number[][]; hue: number }[] = [
  { name: "Kick", bands: [[rowOf(40), rowOf(110)]], hue: 0 },
  { name: "Snare", bands: [[rowOf(150), rowOf(300)], [rowOf(1800), rowOf(5000)]], hue: 28 },
  { name: "Hi-hat", bands: [[rowOf(7000), rowOf(16000)]], minus: [[rowOf(1800), rowOf(5000)]], hue: 52 },
];
const PERCUSSION = new Set(["Kick drum", "Snare drum", "Hi-hat / cymbals"]);
const hueOfHz = (hz: number) => logPos(hz) * 280;

/**
 * Mean linear amplitude of a band. Frames are on a 0..1 dB scale; jumps
 * measured there make tiny wobbles in a quiet band look as big as real hits,
 * while in linear amplitude loud hits dominate.
 */
function bandAmp(frame: ArrayLike<number>, lo: number, hi: number, dbRange: number) {
  let s = 0;
  for (let r = lo; r <= hi; r++) s += Math.pow(10, ((frame[r] - 1) * dbRange) / 20);
  return s / (hi - lo + 1);
}

export function frameMedian(frame: ArrayLike<number>) {
  const a = Array.from(frame).sort((x, y) => x - y);
  return a[a.length >> 1] ?? 0;
}

/** Index of the first time ≥ x. */
function lowerBound(times: number[], x: number) {
  let lo = 0;
  let hi = times.length;
  while (lo < hi) {
    const m = (lo + hi) >> 1;
    if (times[m] < x) lo = m + 1;
    else hi = m;
  }
  return lo;
}

export class Timeline {
  times: number[] = [];
  flux: number[] = [];
  lanes = new Map<string, Lane>();
  bpm = 120;
  /** Pitch-class energy per SEG segment: whole mix, and per instrument lane. */
  segs: Float64Array[] = [];
  laneSegs = new Map<string, Float64Array[]>();
  private prevDrum = DRUMS.map((d) => [...d.bands, ...(d.minus ?? [])].map(() => 0));
  private prevFrame: Float32Array | null = null;
  private rowMap: { bands: LaneBand[] | null; rowToLane: Int16Array; names: string[] } = {
    bands: null,
    rowToLane: new Int16Array(0),
    names: [],
  };
  private pathCache = new Map<string, { n: number; path: Int16Array }>();

  /** @param dbRange decibels spanned by the 0..1 frame values (file analysis 65, live analyser 80). */
  constructor(private dbRange = 65) {}

  get duration() {
    return this.times.length ? this.times[this.times.length - 1] : 0;
  }

  /**
   * Adds one spectrum frame (ROWS values, 0..1) and the tonal lane levels at
   * that moment. `bands` (optional) lets per-instrument pitch classes be collected.
   */
  addFrame(time: number, frame: ArrayLike<number>, tonal: TonalLevel[], bands?: LaneBand[]) {
    this.addChroma(time, frame, bands);
    const idx = this.times.length;
    this.times.push(time);

    let fl = 0;
    if (this.prevFrame) for (let r = 0; r < ROWS; r++) fl += Math.max(0, frame[r] - this.prevFrame[r]);
    this.flux.push(fl);
    this.prevFrame = Float32Array.from(frame);

    const touched = new Set<string>();
    const put = (name: string, kind: LaneKind, hue: number, hz: number, v: number) => {
      let lane = this.lanes.get(name);
      if (!lane) {
        lane = { name, kind, hue, hz, values: new Array(idx).fill(0), peak: 0, scale: 0, scaleAt: -1 };
        this.lanes.set(name, lane);
      }
      if (touched.has(name)) lane.values[idx] += v;
      else lane.values.push(v);
      touched.add(name);
      lane.peak = Math.max(lane.peak, lane.values[idx]);
    };

    DRUMS.forEach((d, i) => {
      let jump = Infinity;
      d.bands.forEach(([lo, hi], j) => {
        const m = bandAmp(frame, lo, hi, this.dbRange);
        jump = Math.min(jump, m - this.prevDrum[i][j]);
        this.prevDrum[i][j] = m;
      });
      d.minus?.forEach(([lo, hi], j) => {
        const k = d.bands.length + j;
        const m = bandAmp(frame, lo, hi, this.dbRange);
        jump -= Math.max(0, m - this.prevDrum[i][k]);
        this.prevDrum[i][k] = m;
      });
      // First frame has no "before": a jump from silence isn't a hit.
      put(d.name, "drum", d.hue, 0, idx === 0 ? 0 : Math.max(0, jump));
    });
    for (const t of tonal) put(t.name, "tonal", hueOfHz(t.hz), t.hz, Math.max(0, t.level));
    for (const lane of this.lanes.values()) if (!touched.has(lane.name)) lane.values.push(0);
  }

  private addChroma(time: number, frame: ArrayLike<number>, bands?: LaneBand[]) {
    const si = Math.max(0, Math.floor(time / SEG));
    while (this.segs.length <= si) this.segs.push(new Float64Array(12));
    let lanes: { rowToLane: Int16Array; chroma: Float64Array[] } | undefined;
    if (bands && bands.length) {
      if (this.rowMap.bands !== bands) {
        const names = [...new Set(bands.map((b) => b.name))];
        const rowToLane = new Int16Array(frame.length).fill(-1);
        for (const b of bands) for (let r = b.rowLo; r <= Math.min(frame.length - 1, b.rowHi); r++) rowToLane[r] = names.indexOf(b.name);
        this.rowMap = { bands, rowToLane, names };
      }
      const chroma = this.rowMap.names.map((n) => {
        let arr = this.laneSegs.get(n);
        if (!arr) {
          arr = [];
          this.laneSegs.set(n, arr);
        }
        while (arr.length <= si) arr.push(new Float64Array(12));
        return arr[si];
      });
      lanes = { rowToLane: this.rowMap.rowToLane, chroma };
    }
    accumulateChroma(frame, this.segs[si], lanes);
  }

  /** Key per segment (Viterbi path) for the whole mix (name = null) or one instrument; −1 = no notes. */
  keyPathFor(name: string | null) {
    const segs = name === null ? this.segs : this.laneSegs.get(name);
    if (!segs) return null;
    const id = name ?? "\u0000song";
    const hit = this.pathCache.get(id);
    if (hit && hit.n === segs.length) return hit.path;
    // Instruments play fewer notes than the whole mix, so look at a wider window.
    const path = keyPath(segs, name === null ? 5 : 7);
    this.pathCache.set(id, { n: segs.length, path });
    return path;
  }

  /** Total pitch-class energy between two times (whole track by default). */
  chromaTotal(name: string | null, t0 = 0, t1 = Infinity) {
    const segs = name === null ? this.segs : (this.laneSegs.get(name) ?? []);
    const out = new Float64Array(12);
    const a = Math.max(0, Math.floor(t0 / SEG));
    const b = Math.min(segs.length - 1, Math.floor(t1 / SEG));
    for (let i = a; i <= b; i++) for (let p = 0; p < 12; p++) out[p] += segs[i][p];
    return out;
  }

  /** Overall key of the mix or of one instrument. */
  keyOf(name: string | null) {
    return estimateKey(this.chromaTotal(name));
  }

  /** Re-estimates tempo from the last `windowSec` seconds (keeps the old value if unclear). */
  updateBpm(windowSec = Infinity) {
    const n = this.times.length;
    if (n < 32) return;
    const start = lowerBound(this.times, this.duration - windowSec);
    const dt = (this.times[n - 1] - this.times[start]) / Math.max(1, n - 1 - start);
    const bpm = estimateBpm(this.flux.slice(start), dt);
    if (bpm) this.bpm = bpm;
  }

  /** Lanes in display order: drums first, then instruments low → high. */
  ordered() {
    const all = [...this.lanes.values()];
    const drums = DRUMS.map((d) => this.lanes.get(d.name)).filter((l): l is Lane => !!l);
    const tonal = all.filter((l) => l.kind === "tonal" && l.peak > 0).sort((a, b) => a.hz - b.hz);
    return [...drums, ...tonal];
  }

  /** Activity (0..1) of a lane between two times: max for drums (short hits), mean for instruments. */
  level(lane: Lane, t0: number, t1: number) {
    const i0 = lowerBound(this.times, t0);
    const i1 = Math.max(i0 + 1, lowerBound(this.times, t1));
    if (i0 >= this.times.length) return 0;
    let m = 0;
    let s = 0;
    let c = 0;
    for (let i = i0; i < Math.min(i1, lane.values.length); i++) {
      m = Math.max(m, lane.values[i]);
      s += lane.values[i];
      c++;
    }
    const v = lane.kind === "drum" ? m : s / (c || 1);
    const scale = this.scaleOf(lane);
    return scale > 0 ? Math.min(1, v / scale) : 0;
  }

  /**
   * Full scale for a lane: a high percentile of its non-zero values rather than
   * the single loudest one, so one outlier can't make every other hit look quiet.
   * Recomputed only every ~2 s of new data.
   */
  private scaleOf(lane: Lane) {
    if (lane.scaleAt < 0 || lane.values.length - lane.scaleAt > 60) {
      const nz = lane.values.filter((v) => v > 0).sort((a, b) => a - b);
      const q = 0.9;
      lane.scale = nz.length ? nz[Math.min(nz.length - 1, Math.floor(nz.length * q))] : 0;
      lane.scaleAt = lane.values.length;
    }
    return lane.scale;
  }

  /** Level at which a step counts as a hit. Drums need a clear onset. */
  static hitThreshold(lane: Lane) {
    return lane.kind === "drum" ? 0.45 : 0.3;
  }
}

/** Tempo from an onset curve sampled every `dt` seconds; null if no clear beat. */
export function estimateBpm(flux: number[], dt: number) {
  if (!(dt > 0) || flux.length < 16) return null;
  // Onset strength: flux above its local (~0.5 s) average.
  const w = Math.max(1, Math.round(0.25 / dt));
  const on = flux.map((_, i) => {
    let s = 0;
    let c = 0;
    for (let j = Math.max(0, i - w); j <= Math.min(flux.length - 1, i + w); j++) {
      s += flux[j];
      c++;
    }
    return Math.max(0, flux[i] - s / c);
  });
  const ac = (lag: number) => {
    let s = 0;
    for (let i = lag; i < on.length; i++) s += on[i] * on[i - lag];
    return s / (on.length - lag);
  };
  const ac0 = ac(0);
  if (ac0 <= 0) return null;
  const minLag = Math.max(1, Math.floor(60 / 180 / dt));
  const maxLag = Math.min(on.length - 2, Math.ceil(60 / 70 / dt));
  let best = -1;
  let bestLag = 0;
  for (let lag = minLag; lag <= maxLag; lag++) {
    const bpm = 60 / (lag * dt);
    const prior = Math.exp(-0.5 * (Math.log2(bpm / 120) / 0.6) ** 2); // mild pull toward 120
    const v = ac(lag) * prior;
    if (v > best) {
      best = v;
      bestLag = lag;
    }
  }
  if (!bestLag || ac(bestLag) < 0.1 * ac0) return null;
  return Math.round(60 / (bestLag * dt));
}

/** Instrument name and frequency for each kept cluster (overtones → their fundamental's instrument). */
export function laneBands(kept: FreqCluster[], labels: MusicLabels): LaneBand[] {
  return kept.map((c, i) => {
    const f = labels.notes[i]?.harmonicOf ?? i;
    const fund = kept[f];
    // Drums have their own onset lanes, so name instrument lanes after the best non-drum match.
    const name = labels.notes[f]?.instruments.find((n) => !PERCUSSION.has(n)) ?? (fund.hz < 250 ? "Bass" : "Tone");
    return {
      name,
      hz: fund.hz,
      rowLo: c.rowLo,
      rowHi: c.rowHi,
    };
  });
}

/** Whole-file timeline from the offline analysis and its k-means clusters. */
export function buildFileTimeline(a: Analysis, c: Clustering, labels: MusicLabels) {
  const tl = new Timeline();
  const kept = c.clusters.filter((x) => x.kept);
  const bands = laneBands(kept, labels);
  const frameSec = a.hopSec ?? a.duration / a.frames;
  // A hit shows up as soon as it enters the FFT window, so date each frame
  // near the window's end rather than its start.
  const offset = (a.windowSec ?? 0) * 0.8;
  for (let f = 0; f < a.frames; f++) {
    const tonal = kept.map((cl, i) => ({ name: bands[i].name, hz: bands[i].hz, level: cl.envelope[f] }));
    tl.addFrame(f * frameSec + offset, a.data.subarray(f * a.rows, (f + 1) * a.rows), tonal, bands);
  }
  tl.updateBpm();
  return tl;
}

/** Width of the row-label column (CSS px): narrower on phones so the plot keeps its room. */
export const labelW = () => (typeof document !== "undefined" && document.documentElement.clientWidth < 560 ? 84 : 120);
const ROW_H = 26;
const HEAD_H = 20;

export function laneCanvasHeight(lanes: number) {
  return HEAD_H + Math.max(1, lanes) * ROW_H + 4;
}

export function laneLabel(g: CanvasRenderingContext2D, lane: { name: string; hue: number }, y: number, h: number, dpr: number) {
  const pal = palette();
  g.fillStyle = pal.labelBg;
  g.beginPath();
  g.roundRect(2 * dpr, y + 2 * dpr, (labelW() - 10) * dpr, h - 4 * dpr, 4 * dpr);
  g.fill();
  g.fillStyle = `hsl(${lane.hue} 85% 55%)`;
  g.fillRect(2 * dpr, y + 2 * dpr, 4 * dpr, h - 4 * dpr);
  g.fillStyle = pal.textStrong;
  g.font = `${11 * dpr}px system-ui, sans-serif`;
  g.textAlign = "left";
  g.textBaseline = "middle";
  g.fillText(lane.name, 12 * dpr, y + h / 2, (labelW() - 24) * dpr);
}

/** Continuous lane graph: one row per instrument, filled with its activity over [t0, t1]. */
export function drawActivity(canvas: HTMLCanvasElement, tl: Timeline, t0: number, t1: number, playhead: number | null) {
  const dpr = window.devicePixelRatio || 1;
  const g = canvas.getContext("2d")!;
  const W = canvas.width;
  const lanes = tl.ordered();
  const head = HEAD_H * dpr;
  const rowH = ROW_H * dpr;
  const x0 = labelW() * dpr;
  const plotW = W - x0;
  const span = t1 - t0;
  const pal = palette();
  g.clearRect(0, 0, W, canvas.height);

  // Time grid.
  g.font = `${10 * dpr}px ui-monospace, Menlo, monospace`;
  g.textBaseline = "top";
  g.textAlign = "center";
  const stepT = span > 40 ? 10 : 5;
  for (let t = Math.max(0, Math.ceil(t0 / stepT) * stepT); t <= t1; t += stepT) {
    const x = x0 + ((t - t0) / span) * plotW;
    g.fillStyle = pal.grid;
    g.fillRect(Math.round(x), head, dpr, canvas.height - head);
    g.fillStyle = pal.axis;
    g.fillText(`${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, "0")}`, x, 3 * dpr);
  }

  const colW = Math.max(1, Math.round(2 * dpr));
  lanes.forEach((lane, li) => {
    const y = head + li * rowH;
    g.fillStyle = li % 2 ? pal.stripeB : pal.stripeA;
    g.fillRect(x0, y, plotW, rowH);
    laneLabel(g, lane, y, rowH, dpr);
    for (let x = 0; x < plotW; x += colW) {
      const ta = t0 + (x / plotW) * span;
      const tb = t0 + ((x + colW) / plotW) * span;
      if (ta < 0 || ta > tl.duration) continue;
      const v = tl.level(lane, ta, tb);
      if (v < 0.03) continue;
      const h = v * (rowH - 4 * dpr);
      g.fillStyle = `hsl(${lane.hue} 85% ${pal.fillL + v * pal.fillRange}%)`;
      g.fillRect(x0 + x, y + rowH - 2 * dpr - h, colW, h);
    }
  });

  if (playhead !== null && playhead >= t0 && playhead <= t1) {
    const x = x0 + ((playhead - t0) / span) * plotW;
    g.fillStyle = pal.playhead;
    g.fillRect(Math.round(x), head, 1.5 * dpr, canvas.height - head);
  }
}

/** Step-sequencer grid: one row per instrument, one cell per 16th-note step. */
export function drawPattern(
  canvas: HTMLCanvasElement,
  tl: Timeline,
  firstStep: number,
  steps: number,
  currentStep: number | null,
) {
  const dpr = window.devicePixelRatio || 1;
  const g = canvas.getContext("2d")!;
  const W = canvas.width;
  const lanes = tl.ordered();
  const head = HEAD_H * dpr;
  const rowH = ROW_H * dpr;
  const x0 = labelW() * dpr;
  const cellW = (W - x0) / steps;
  const stepSec = 60 / tl.bpm / 4;
  const pad = Math.max(1, 1.5 * dpr);
  const pal = palette();
  g.clearRect(0, 0, W, canvas.height);

  // Bar / beat header.
  g.font = `${10 * dpr}px ui-monospace, Menlo, monospace`;
  g.textBaseline = "top";
  g.textAlign = "left";
  for (let i = 0; i < steps; i++) {
    const s = firstStep + i;
    if (s % 16 === 0) {
      g.fillStyle = pal.text;
      g.fillText(String(s / 16 + 1), x0 + i * cellW + 3 * dpr, 4 * dpr);
    } else if (s % 4 === 0) {
      g.fillStyle = pal.axis;
      g.fillRect(x0 + i * cellW, 12 * dpr, dpr, 5 * dpr);
    }
  }

  lanes.forEach((lane, li) => {
    const y = head + li * rowH;
    laneLabel(g, lane, y, rowH, dpr);
    for (let i = 0; i < steps; i++) {
      const s = firstStep + i;
      const x = x0 + i * cellW;
      const beatGroup = Math.floor(s / 4) % 2;
      const t0 = s * stepSec;
      const known = t0 <= tl.duration && s >= 0;
      const v = known ? tl.level(lane, t0, t0 + stepSec) : 0;
      const hit = v >= Timeline.hitThreshold(lane);
      if (hit) {
        g.fillStyle = `hsl(${lane.hue} 85% ${pal.fillL + v * pal.fillRange}%)`;
      } else {
        // Alternate shading every 4 steps (one beat), dimmer where nothing is recorded yet.
        g.fillStyle = !known ? pal.cellEmpty : beatGroup ? pal.cellB : pal.cellA;
      }
      g.beginPath();
      g.roundRect(x + pad, y + pad, cellW - 2 * pad, rowH - 2 * pad, 3 * dpr);
      g.fill();
      if (hit) {
        g.fillStyle = "rgba(255,255,255,0.25)";
        g.fillRect(x + pad + 2 * dpr, y + pad + 2 * dpr, cellW - 2 * pad - 4 * dpr, 2 * dpr);
      }
    }
  });

  if (currentStep !== null && currentStep >= firstStep && currentStep < firstStep + steps) {
    const x = x0 + (currentStep - firstStep) * cellW;
    g.strokeStyle = pal.playhead;
    g.lineWidth = 1.5 * dpr;
    g.strokeRect(x + pad / 2, head - 2 * dpr, cellW - pad, lanes.length * rowH + 2 * dpr);
  }
}
