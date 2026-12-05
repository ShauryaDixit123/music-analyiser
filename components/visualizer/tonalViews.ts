/**
 * Canvas views of the tonal timeline:
 *  - drawKeyProgression: one row for the song and one per instrument; each row
 *    is a run of coloured blocks, one colour per key (circle-of-fifths hues,
 *    minor keys darker), labelled where the key changes.
 *  - drawChromagram: 12 pitch-class rows over time for the song or one
 *    instrument; rows that belong to the song's key are marked.
 */

import { labelW, laneLabel, SEG, type Timeline } from "./pattern";
import { palette } from "./theme";
import { degreeIn, keyColor, keyFromIndex, keyShort, PITCHES, type Key } from "./tonal";

const ROW_H = 26;
const HEAD_H = 20;
const CHROMA_ROW = 15;

export interface KeyRow {
  name: string;
  hue: number;
  /** null = the whole mix */
  lane: string | null;
}

/** Song row + one row per instrument that has pitched notes. */
export function keyRows(tl: Timeline): KeyRow[] {
  const rows: KeyRow[] = [{ name: "Whole song", hue: 220, lane: null }];
  for (const lane of tl.ordered()) {
    if (lane.kind !== "tonal" || !tl.laneSegs.has(lane.name)) continue;
    rows.push({ name: lane.name, hue: lane.hue, lane: lane.name });
  }
  return rows;
}

export const keyCanvasHeight = (rows: number) => HEAD_H + Math.max(1, rows) * ROW_H + 4;
export const chromaCanvasHeight = () => HEAD_H + 12 * CHROMA_ROW + 4;

function timeGrid(g: CanvasRenderingContext2D, W: number, H: number, t0: number, t1: number, dpr: number) {
  const pal = palette();
  const x0 = labelW() * dpr;
  const span = t1 - t0;
  const stepT = span > 40 ? 10 : 5;
  g.font = `${10 * dpr}px ui-monospace, Menlo, monospace`;
  g.textBaseline = "top";
  g.textAlign = "center";
  for (let t = Math.max(0, Math.ceil(t0 / stepT) * stepT); t <= t1; t += stepT) {
    const x = x0 + ((t - t0) / span) * (W - x0);
    g.fillStyle = pal.grid;
    g.fillRect(Math.round(x), HEAD_H * dpr, dpr, H - HEAD_H * dpr);
    g.fillStyle = pal.axis;
    g.fillText(`${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, "0")}`, x, 3 * dpr);
  }
}

function playheadLine(g: CanvasRenderingContext2D, W: number, H: number, t0: number, t1: number, t: number | null, dpr: number) {
  if (t === null || t < t0 || t > t1) return;
  const x0 = labelW() * dpr;
  const x = x0 + ((t - t0) / (t1 - t0)) * (W - x0);
  g.fillStyle = palette().playhead;
  g.fillRect(Math.round(x), HEAD_H * dpr, 1.5 * dpr, H - HEAD_H * dpr);
}

export function drawKeyProgression(canvas: HTMLCanvasElement, tl: Timeline, t0: number, t1: number, playhead: number | null) {
  const dpr = window.devicePixelRatio || 1;
  const g = canvas.getContext("2d")!;
  const W = canvas.width;
  const H = canvas.height;
  const pal = palette();
  const rows = keyRows(tl);
  const x0 = labelW() * dpr;
  const plotW = W - x0;
  const rowH = ROW_H * dpr;
  const head = HEAD_H * dpr;
  const xOf = (t: number) => x0 + ((t - t0) / (t1 - t0)) * plotW;
  g.clearRect(0, 0, W, H);
  timeGrid(g, W, H, t0, t1, dpr);

  rows.forEach((row, ri) => {
    const y = head + ri * rowH;
    g.fillStyle = ri % 2 ? pal.stripeB : pal.stripeA;
    g.fillRect(x0, y, plotW, rowH);
    laneLabel(g, row, y, rowH, dpr);
    const path = tl.keyPathFor(row.lane);
    if (!path) return;
    const first = Math.max(0, Math.floor(t0 / SEG));
    const last = Math.min(path.length - 1, Math.ceil(t1 / SEG));
    // Runs of the same key.
    let i = first;
    while (i <= last) {
      const k = path[i];
      let j = i;
      while (j + 1 <= last && path[j + 1] === k) j++;
      if (k >= 0) {
        const key = keyFromIndex(k);
        const xa = Math.max(x0, xOf(i * SEG));
        const xb = Math.min(W, xOf((j + 1) * SEG));
        if (xb > xa) {
          g.fillStyle = keyColor(key, row.lane === null ? 0.95 : 0.75);
          g.beginPath();
          g.roundRect(xa + dpr, y + 3 * dpr, Math.max(1, xb - xa - 2 * dpr), rowH - 6 * dpr, 4 * dpr);
          g.fill();
          if (xb - xa > 28 * dpr) {
            g.fillStyle = "#ffffff";
            g.font = `600 ${10.5 * dpr}px system-ui, sans-serif`;
            g.textAlign = "left";
            g.textBaseline = "middle";
            g.fillText(keyShort(key), xa + 6 * dpr, y + rowH / 2, xb - xa - 10 * dpr);
          }
        }
      }
      i = j + 1;
    }
  });
  playheadLine(g, W, H, t0, t1, playhead, dpr);
}

/** Pitch-class heat map over time; `songKey` marks the rows that belong to the key. */
export function drawChromagram(
  canvas: HTMLCanvasElement,
  tl: Timeline,
  lane: string | null,
  t0: number,
  t1: number,
  playhead: number | null,
  songKey: Key | null,
) {
  const dpr = window.devicePixelRatio || 1;
  const g = canvas.getContext("2d")!;
  const W = canvas.width;
  const H = canvas.height;
  const pal = palette();
  const x0 = labelW() * dpr;
  const plotW = W - x0;
  const rowH = CHROMA_ROW * dpr;
  const head = HEAD_H * dpr;
  g.clearRect(0, 0, W, H);
  timeGrid(g, W, H, t0, t1, dpr);

  // Row labels, B at the top, C at the bottom.
  g.font = `${10.5 * dpr}px ui-monospace, Menlo, monospace`;
  g.textBaseline = "middle";
  for (let pc = 0; pc < 12; pc++) {
    const y = head + (11 - pc) * rowH;
    const d = songKey ? degreeIn(pc, songKey) : null;
    g.fillStyle = d?.inKey ? keyColor(songKey!, pal.dark ? 0.18 : 0.14) : pc % 2 ? pal.stripeB : pal.stripeA;
    g.fillRect(x0, y, plotW, rowH);
    g.textAlign = "left";
    g.fillStyle = d?.inKey ? pal.textStrong : pal.axis;
    g.fillText(PITCHES[pc], 6 * dpr, y + rowH / 2);
    if (d?.inKey) {
      g.textAlign = "right";
      g.fillStyle = pal.axis;
      g.fillText(`${d.degree}`, (labelW() - 10) * dpr, y + rowH / 2);
    }
  }

  const segs = lane === null ? tl.segs : (tl.laneSegs.get(lane) ?? []);
  const first = Math.max(0, Math.floor(t0 / SEG));
  const last = Math.min(segs.length - 1, Math.ceil(t1 / SEG));
  for (let i = first; i <= last; i++) {
    const s = segs[i];
    let mx = 0;
    for (let p = 0; p < 12; p++) mx = Math.max(mx, s[p]);
    if (mx <= 0) continue;
    const xa = Math.max(x0, x0 + ((i * SEG - t0) / (t1 - t0)) * plotW);
    const xb = Math.min(W, x0 + (((i + 1) * SEG - t0) / (t1 - t0)) * plotW);
    if (xb <= xa) continue;
    for (let pc = 0; pc < 12; pc++) {
      const v = Math.pow(s[pc] / mx, 0.8);
      if (v < 0.05) continue;
      const hue = ((pc * 7) % 12) * 30; // circle-of-fifths hue
      g.fillStyle = `hsl(${hue} 80% ${pal.dark ? 35 + v * 25 : 70 - v * 25}% / ${0.25 + 0.75 * v})`;
      g.fillRect(xa, head + (11 - pc) * rowH + dpr, xb - xa + 0.5, rowH - 2 * dpr);
    }
  }
  playheadLine(g, W, H, t0, t1, playhead, dpr);
}
