/**
 * Offline analysis of a whole decoded audio file: a short-time Fourier transform
 * over the full track, resampled onto a log-frequency axis, plus per-frequency
 * summaries (loudest and average level) and the most prominent tones.
 */

export const MIN_HZ = 20;
export const MAX_HZ = 20000;
export const ROWS = 320; // log-frequency resolution of the stored spectrogram
const FFT_SIZE = 4096;
const MAX_FRAMES = 2400; // time resolution cap for long tracks
const DB_RANGE = 65; // dynamic range shown, below the loudest point in the file

export interface Peak {
  hz: number;
  db: number; // average level relative to the strongest peak (0 = strongest)
}

export interface Analysis {
  frames: number;
  rows: number;
  /** frames × rows, row 0 = lowest frequency, values 0..1. */
  data: Float32Array;
  /** Loudest level each frequency row reached anywhere in the file (0..1). */
  rowMax: Float32Array;
  /** Average level of each frequency row over the file (0..1). */
  rowMean: Float32Array;
  duration: number;
  peaks: Peak[];
  /** Seconds between frames and length of each FFT window (file analysis only). */
  hopSec?: number;
  windowSec?: number;
}

export function logPos(hz: number) {
  return Math.log(hz / MIN_HZ) / Math.log(MAX_HZ / MIN_HZ);
}
export function hzAt(pos: number) {
  return MIN_HZ * Math.pow(MAX_HZ / MIN_HZ, pos);
}

const NOTES = ["C", "C♯", "D", "D♯", "E", "F", "F♯", "G", "G♯", "A", "A♯", "B"];
export function noteName(hz: number) {
  const midi = Math.round(69 + 12 * Math.log2(hz / 440));
  return `${NOTES[((midi % 12) + 12) % 12]}${Math.floor(midi / 12) - 1}`;
}

/** In-place iterative radix-2 FFT. */
function makeFft(n: number) {
  const levels = Math.log2(n);
  const rev = new Uint32Array(n);
  for (let i = 0; i < n; i++) {
    let r = 0;
    for (let b = 0; b < levels; b++) r |= ((i >> b) & 1) << (levels - 1 - b);
    rev[i] = r;
  }
  const cos = new Float64Array(n / 2);
  const sin = new Float64Array(n / 2);
  for (let i = 0; i < n / 2; i++) {
    cos[i] = Math.cos((2 * Math.PI * i) / n);
    sin[i] = -Math.sin((2 * Math.PI * i) / n);
  }
  return (re: Float64Array, im: Float64Array) => {
    for (let i = 0; i < n; i++) {
      const j = rev[i];
      if (j > i) {
        let t = re[i];
        re[i] = re[j];
        re[j] = t;
        t = im[i];
        im[i] = im[j];
        im[j] = t;
      }
    }
    for (let size = 2; size <= n; size <<= 1) {
      const half = size >> 1;
      const step = n / size;
      for (let start = 0; start < n; start += size) {
        for (let k = 0; k < half; k++) {
          const a = start + k;
          const b = a + half;
          const wr = cos[k * step];
          const wi = sin[k * step];
          const tr = re[b] * wr - im[b] * wi;
          const ti = re[b] * wi + im[b] * wr;
          re[b] = re[a] - tr;
          im[b] = im[a] - ti;
          re[a] += tr;
          im[a] += ti;
        }
      }
    }
  };
}

export async function analyzeBuffer(
  buffer: AudioBuffer,
  onProgress: (fraction: number) => void,
  isCancelled: () => boolean,
): Promise<Analysis | null> {
  // Mono mixdown.
  const n = buffer.length;
  const mono = new Float32Array(n);
  for (let c = 0; c < buffer.numberOfChannels; c++) {
    const ch = buffer.getChannelData(c);
    for (let i = 0; i < n; i++) mono[i] += ch[i] / buffer.numberOfChannels;
  }

  const N = FFT_SIZE;
  const half = N / 2;
  const binHz = buffer.sampleRate / N;
  const hop = Math.max(512, Math.floor(Math.max(0, n - N) / MAX_FRAMES));
  const frames = Math.max(1, Math.floor(Math.max(0, n - N) / hop) + 1);

  const window = new Float64Array(N);
  for (let i = 0; i < N; i++) window[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (N - 1));
  const ampScale = 2 / (N / 2); // full-scale sine → 1.0 with a Hann window

  // Which FFT bins feed each log-frequency row.
  const rowLo = new Int32Array(ROWS);
  const rowHi = new Int32Array(ROWS);
  const rowCenter = new Float64Array(ROWS);
  for (let r = 0; r < ROWS; r++) {
    const f0 = hzAt(r / ROWS);
    const f1 = hzAt((r + 1) / ROWS);
    rowCenter[r] = Math.sqrt(f0 * f1) / binHz;
    rowLo[r] = Math.ceil(f0 / binHz);
    rowHi[r] = Math.min(half - 1, Math.floor(f1 / binHz));
  }

  const fft = makeFft(N);
  const re = new Float64Array(N);
  const im = new Float64Array(N);
  const mag = new Float64Array(half);
  const binMean = new Float64Array(half);
  const dbData = new Float32Array(frames * ROWS);
  let globalMax = -Infinity;

  for (let f = 0; f < frames; f++) {
    const off = f * hop;
    for (let i = 0; i < N; i++) {
      const s = off + i < n ? mono[off + i] : 0;
      re[i] = s * window[i];
      im[i] = 0;
    }
    fft(re, im);
    for (let k = 0; k < half; k++) {
      mag[k] = Math.hypot(re[k], im[k]) * ampScale;
      binMean[k] += mag[k] / frames;
    }
    for (let r = 0; r < ROWS; r++) {
      let m = 0;
      if (rowCenter[r] >= half - 1) {
        m = 0; // above Nyquist
      } else if (rowHi[r] >= rowLo[r]) {
        for (let k = rowLo[r]; k <= rowHi[r]; k++) if (mag[k] > m) m = mag[k];
      } else {
        // Row narrower than one bin (bass end): interpolate.
        const x = rowCenter[r];
        const k = Math.floor(x);
        m = mag[k] + (mag[k + 1] - mag[k]) * (x - k);
      }
      const db = 20 * Math.log10(m + 1e-12);
      dbData[f * ROWS + r] = db;
      if (db > globalMax) globalMax = db;
    }

    if (f % 40 === 39) {
      onProgress(f / frames);
      await new Promise((r) => setTimeout(r, 0));
      if (isCancelled()) return null;
    }
  }

  // Normalise to 0..1 over the top DB_RANGE dB of the file.
  const floor = globalMax - DB_RANGE;
  const data = new Float32Array(frames * ROWS);
  const rowMax = new Float32Array(ROWS);
  const rowMean = new Float32Array(ROWS);
  for (let f = 0; f < frames; f++) {
    for (let r = 0; r < ROWS; r++) {
      const v = Math.min(1, Math.max(0, (dbData[f * ROWS + r] - floor) / DB_RANGE));
      data[f * ROWS + r] = v;
      if (v > rowMax[r]) rowMax[r] = v;
      rowMean[r] += v / frames;
    }
  }

  // Prominent tones: local maxima of the average spectrum, at least a semitone apart.
  const meanDb = Array.from(binMean, (m) => 20 * Math.log10(m + 1e-12));
  const candidates: Peak[] = [];
  const lo = Math.max(2, Math.ceil(MIN_HZ / binHz));
  const hi = Math.min(half - 3, Math.floor(MAX_HZ / binHz));
  for (let k = lo; k <= hi; k++) {
    const v = meanDb[k];
    if (v > meanDb[k - 1] && v >= meanDb[k + 1] && v > meanDb[k - 2] && v >= meanDb[k + 2]) {
      const a = meanDb[k - 1];
      const c = meanDb[k + 1];
      const p = (0.5 * (a - c)) / (a - 2 * v + c || 1);
      candidates.push({ hz: (k + p) * binHz, db: v });
    }
  }
  candidates.sort((x, y) => y.db - x.db);
  const peaks: Peak[] = [];
  const top = candidates[0]?.db ?? 0;
  for (const c of candidates) {
    if (peaks.length >= 10 || c.db < top - 40) break;
    if (peaks.some((p) => Math.abs(Math.log2(c.hz / p.hz)) < 1 / 12)) continue;
    peaks.push({ hz: c.hz, db: c.db - top });
  }

  onProgress(1);
  return {
    frames,
    rows: ROWS,
    data,
    rowMax,
    rowMean,
    duration: buffer.duration,
    peaks,
    hopSec: hop / buffer.sampleRate,
    windowSec: N / buffer.sampleRate,
  };
}
