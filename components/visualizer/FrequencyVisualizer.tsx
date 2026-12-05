"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { analyzeBuffer, hzAt, logPos, noteName, ROWS, type Analysis } from "./analyze";
import { clusterFrequencies, type Clustering, type FreqCluster } from "./cluster";
import { labelClusters, type MusicLabels } from "./music";
import {
  buildFileTimeline,
  drawActivity,
  drawPattern,
  frameMedian,
  LABEL_W,
  laneBands,
  laneCanvasHeight,
  Timeline,
  type LaneBand,
} from "./pattern";
import styles from "./visualizer.module.css";

const BAR_COUNT = 140;
const PATTERN_STEPS = 64; // 4 bars of 16th notes
const ACTIVITY_WINDOW = 20; // seconds shown in the activity graph
const LIVE_FRAMES = 150; // ~5 s of live history (one frame every ~33 ms)
const GRID_HZ = [50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000];
const BG = "#07090d";
const BG_RGB = [7, 9, 13];

type Source = "file" | "mic" | null;

/** Bass is red, mids are yellow/green, treble is blue/violet. */
function hueAt(pos: number) {
  return pos * 280;
}
function formatHz(hz: number) {
  return hz >= 1000 ? `${(hz / 1000).toFixed(hz >= 10000 ? 0 : 1)}k` : `${Math.round(hz)}`;
}
function formatPeakHz(hz: number) {
  return hz >= 1000 ? `${(hz / 1000).toFixed(2)} kHz` : `${Math.round(hz)} Hz`;
}
function formatTime(s: number) {
  return `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
}
function hslToRgb(h: number, s: number, l: number): [number, number, number] {
  const a = s * Math.min(l, 1 - l);
  const f = (n: number) => {
    const k = (n + h / 30) % 12;
    return 255 * (l - a * Math.max(-1, Math.min(k - 3, 9 - k, 1)));
  };
  return [f(0), f(8), f(4)];
}

/** Sizes a canvas's backing store to its CSS size × devicePixelRatio. */
function fitCanvas(canvas: HTMLCanvasElement) {
  const dpr = window.devicePixelRatio || 1;
  const w = Math.round(canvas.clientWidth * dpr);
  const h = Math.round(canvas.clientHeight * dpr);
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
    return true;
  }
  return false;
}

/** Vertical gridlines + frequency labels along the bottom of a log-frequency chart. */
function drawFreqGrid(g: CanvasRenderingContext2D, W: number, plotH: number, dpr: number) {
  g.font = `${11 * dpr}px ui-monospace, Menlo, monospace`;
  g.textAlign = "center";
  g.textBaseline = "top";
  for (const hz of GRID_HZ) {
    const x = logPos(hz) * W;
    g.fillStyle = "rgba(255,255,255,0.07)";
    g.fillRect(Math.round(x), 0, dpr, plotH);
    g.fillStyle = "#7c8496";
    g.fillText(formatHz(hz), Math.min(Math.max(x, 12 * dpr), W - 14 * dpr), plotH + 6 * dpr);
  }
}

/** Renders the whole-file spectrogram once into an offscreen canvas (1px per frame × row). */
function renderSpectrogramImage(a: Analysis, data: Float32Array = a.data, gamma = 1.8) {
  const off = document.createElement("canvas");
  off.width = a.frames;
  off.height = a.rows;
  const g = off.getContext("2d")!;
  const img = g.createImageData(a.frames, a.rows);
  const rowRgb = Array.from({ length: a.rows }, (_, r) => hslToRgb(hueAt((r + 0.5) / a.rows), 0.9, 0.58));
  for (let f = 0; f < a.frames; f++) {
    for (let r = 0; r < a.rows; r++) {
      const v = data[f * a.rows + r];
      const t = Math.pow(v, gamma);
      const [cr, cg, cb] = rowRgb[r];
      const i = ((a.rows - 1 - r) * a.frames + f) * 4;
      img.data[i] = BG_RGB[0] + (cr - BG_RGB[0]) * t;
      img.data[i + 1] = BG_RGB[1] + (cg - BG_RGB[1]) * t;
      img.data[i + 2] = BG_RGB[2] + (cb - BG_RGB[2]) * t;
      img.data[i + 3] = 255;
    }
  }
  g.putImageData(img, 0, 0);
  return off;
}

/** Whole-file summary: loudest level each frequency ever reached, and its average level. */
function drawSummary(canvas: HTMLCanvasElement, a: Analysis) {
  const g = canvas.getContext("2d")!;
  const W = canvas.width;
  const H = canvas.height;
  const dpr = window.devicePixelRatio || 1;
  const plotH = H - 22 * dpr;
  g.clearRect(0, 0, W, H);
  drawFreqGrid(g, W, plotH, dpr);

  const colW = W / a.rows;
  for (let r = 0; r < a.rows; r++) {
    const hue = hueAt((r + 0.5) / a.rows);
    const x = r * colW;
    const hMax = a.rowMax[r] * plotH;
    const hMean = a.rowMean[r] * plotH;
    g.fillStyle = `hsl(${hue} 80% 55% / 0.22)`;
    g.fillRect(x, plotH - hMax, colW + 0.5, hMax);
    g.fillStyle = `hsl(${hue} 90% 60%)`;
    g.fillRect(x, plotH - hMax, colW + 0.5, Math.max(dpr, 1.5 * dpr));
    const grad = g.createLinearGradient(0, plotH - hMean, 0, plotH);
    grad.addColorStop(0, `hsl(${hue} 95% 60%)`);
    grad.addColorStop(1, `hsl(${hue} 85% 28%)`);
    g.fillStyle = grad;
    g.fillRect(x, plotH - hMean, colW + 0.5, hMean);
  }

  // Mark the prominent tones.
  g.textAlign = "center";
  g.textBaseline = "bottom";
  g.font = `${10 * dpr}px ui-monospace, Menlo, monospace`;
  a.peaks.forEach((p, i) => {
    const pos = logPos(p.hz);
    const r = Math.min(a.rows - 1, Math.floor(pos * a.rows));
    const x = pos * W;
    const y = plotH - a.rowMean[r] * plotH - 4 * dpr;
    g.fillStyle = "#e7eaf0";
    g.beginPath();
    g.moveTo(x, y);
    g.lineTo(x - 4 * dpr, y - 6 * dpr);
    g.lineTo(x + 4 * dpr, y - 6 * dpr);
    g.fill();
    g.fillText(String(i + 1), x, y - 7 * dpr);
  });
}

/** Draws a whole-track spectrogram image with a playhead; dims the part not yet played. */
function drawTrack(canvas: HTMLCanvasElement, img: HTMLCanvasElement | null, audio: HTMLAudioElement | null) {
  const dpr = window.devicePixelRatio || 1;
  fitCanvas(canvas);
  const g = canvas.getContext("2d")!;
  const W = canvas.width;
  const H = canvas.height;
  g.fillStyle = BG;
  g.fillRect(0, 0, W, H);
  if (!img) return;
  g.imageSmoothingEnabled = true;
  g.imageSmoothingQuality = "high";
  g.drawImage(img, 0, 0, W, H);
  if (audio && audio.duration > 0) {
    const x = (audio.currentTime / audio.duration) * W;
    g.fillStyle = "rgba(7,9,13,0.35)";
    g.fillRect(x, 0, W - x, H);
    g.fillStyle = "#ffffff";
    g.fillRect(Math.round(x), 0, 1.5 * dpr, H);
  }
}

/** Cleaned frequency profile: original average in grey, kept cluster bands, cleaned levels on top. */
function drawClusterSummary(canvas: HTMLCanvasElement, a: Analysis, c: Clustering, names: string[] = []) {
  const g = canvas.getContext("2d")!;
  const W = canvas.width;
  const H = canvas.height;
  const dpr = window.devicePixelRatio || 1;
  const plotH = H - 22 * dpr;
  const colW = W / a.rows;
  g.clearRect(0, 0, W, H);

  // Band shading for each cluster: kept ones tinted, cancelled ones hatched grey.
  for (const cl of c.clusters) {
    const x0 = cl.rowLo * colW;
    const x1 = (cl.rowHi + 1) * colW;
    g.fillStyle = cl.kept ? `hsl(${hueAt((cl.centerRow + 0.5) / a.rows)} 80% 55% / 0.09)` : "rgba(255,255,255,0.025)";
    g.fillRect(x0, 0, x1 - x0, plotH);
  }
  drawFreqGrid(g, W, plotH, dpr);

  // What was there before (faint), so the cancellation is visible.
  g.fillStyle = "rgba(140,150,170,0.22)";
  for (let r = 0; r < a.rows; r++) {
    const h = a.rowMean[r] * plotH;
    g.fillRect(r * colW, plotH - h, colW + 0.5, h);
  }

  // Cleaned levels. Scale the mean so the strongest kept band reaches ~85% height.
  let peakMean = 0;
  for (let r = 0; r < a.rows; r++) peakMean = Math.max(peakMean, c.rowMean[r]);
  const scale = peakMean > 0 ? 0.85 / peakMean : 1;
  for (let r = 0; r < a.rows; r++) {
    if (c.rowMax[r] <= 0) continue;
    const hue = hueAt((r + 0.5) / a.rows);
    const x = r * colW;
    const hMean = Math.min(1, c.rowMean[r] * scale) * plotH;
    const grad = g.createLinearGradient(0, plotH - hMean, 0, plotH);
    grad.addColorStop(0, `hsl(${hue} 95% 62%)`);
    grad.addColorStop(1, `hsl(${hue} 85% 28%)`);
    g.fillStyle = grad;
    g.fillRect(x, plotH - hMean, colW + 0.5, hMean);
  }

  // Cluster centres.
  g.textAlign = "center";
  g.textBaseline = "top";
  g.font = `${10 * dpr}px ui-monospace, Menlo, monospace`;
  let n = 0;
  let lastLabelX = -Infinity;
  for (const cl of c.clusters) {
    if (!cl.kept) continue;
    n++;
    const x = ((cl.centerRow + 0.5) / a.rows) * W;
    g.fillStyle = "rgba(231,234,240,0.55)";
    g.fillRect(Math.round(x), 28 * dpr, dpr, plotH - 28 * dpr);
    g.fillStyle = "#e7eaf0";
    g.fillText(String(n), x, 2 * dpr);
    const name = names[n - 1];
    if (name && x - lastLabelX > 70 * dpr) {
      g.fillStyle = "#aab2c2";
      g.textAlign = x > W - 60 * dpr ? "right" : x < 60 * dpr ? "left" : "center";
      g.fillText(name, x, 15 * dpr);
      g.textAlign = "center";
      lastLabelX = x;
    }
  }
}

export function FrequencyVisualizer() {
  const [source, setSource] = useState<Source>(null);
  const [fileName, setFileName] = useState<string | null>(null);
  const [fileUrl, setFileUrl] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);
  const [peak, setPeak] = useState<{ hz: number; db: number } | null>(null);
  const [analysis, setAnalysis] = useState<Analysis | null>(null);
  const [progress, setProgress] = useState<number | null>(null);

  const [live, setLive] = useState<{ clustering: Clustering; labels: MusicLabels } | null>(null);
  const [micPaused, setMicPaused] = useState(false);
  const [patternInfo, setPatternInfo] = useState<{ bpm: number; lanes: number; seconds: number; back: number } | null>(
    null,
  );

  // Automatic: k chosen by silhouette, weak clusters cancelled.
  const clustering = useMemo(() => (analysis ? clusterFrequencies(analysis) : null), [analysis]);
  const labels = useMemo(
    () => (clustering ? labelClusters(clustering.clusters.filter((c) => c.kept), clustering.rowMean) : null),
    [clustering],
  );
  const fileTimeline = useMemo(
    () => (analysis && clustering && labels ? buildFileTimeline(analysis, clustering, labels) : null),
    [analysis, clustering, labels],
  );

  const audioRef = useRef<HTMLAudioElement>(null);
  const spectrumRef = useRef<HTMLCanvasElement>(null);
  const spectroRef = useRef<HTMLCanvasElement>(null);
  const trackRef = useRef<HTMLCanvasElement>(null);
  const summaryRef = useRef<HTMLCanvasElement>(null);
  const cleanTrackRef = useRef<HTMLCanvasElement>(null);
  const cleanSummaryRef = useRef<HTMLCanvasElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const ctxRef = useRef<AudioContext | null>(null);
  const analyserRef = useRef<AnalyserNode | null>(null);
  const fileNodeRef = useRef<MediaElementAudioSourceNode | null>(null);
  const micNodeRef = useRef<MediaStreamAudioSourceNode | null>(null);
  const micStreamRef = useRef<MediaStream | null>(null);
  const rafRef = useRef<number>(0);
  const holdRef = useRef(new Float32Array(BAR_COUNT));
  const trackImageRef = useRef<HTMLCanvasElement | null>(null);
  const cleanImageRef = useRef<HTMLCanvasElement | null>(null);
  const analysisTokenRef = useRef(0);
  const liveCleanRef = useRef<HTMLCanvasElement>(null);
  const liveRingRef = useRef({ data: new Float32Array(LIVE_FRAMES * ROWS), filled: 0, next: 0 });
  const activityRef = useRef<HTMLCanvasElement>(null);
  const patternRef = useRef<HTMLCanvasElement>(null);
  /** Whole live session: every instrument's activity since the mic started (or history was reset). */
  const liveTimelineRef = useRef(new Timeline(80)); // analyser spans -100..-20 dB
  const liveClockRef = useRef(0);
  const liveBandsRef = useRef<LaneBand[]>([]);
  const micPausedRef = useRef(false);
  /** How far (seconds) the timeline views are scrolled back from "now" / the playhead. */
  const viewBackRef = useRef(0);
  const viewRef = useRef({ t0: 0, t1: 1, firstStep: 0, stepSec: 0.125 });
  const fileTimelineRef = useRef<Timeline | null>(null);
  const fileModeRef = useRef(false);

  const resetHold = useCallback(() => {
    holdRef.current.fill(0);
    const ring = liveRingRef.current;
    ring.data.fill(0);
    ring.filled = 0;
    ring.next = 0;
    liveTimelineRef.current = new Timeline(80);
    liveClockRef.current = 0;
    liveBandsRef.current = [];
    viewBackRef.current = 0;
  }, []);

  /** Lazily builds the audio graph: sources → analyser → silent gain → destination. */
  const ensureGraph = useCallback(() => {
    if (!ctxRef.current) {
      const ctx = new AudioContext();
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 8192;
      analyser.smoothingTimeConstant = 0.75;
      analyser.minDecibels = -100;
      analyser.maxDecibels = -20;
      // Keeps the analyser pulled by the graph without making the mic audible.
      const silent = ctx.createGain();
      silent.gain.value = 0;
      analyser.connect(silent).connect(ctx.destination);
      ctxRef.current = ctx;
      analyserRef.current = analyser;
    }
    if (ctxRef.current.state === "suspended") void ctxRef.current.resume();
    return { ctx: ctxRef.current, analyser: analyserRef.current! };
  }, []);

  const stopMic = useCallback(() => {
    micPausedRef.current = false;
    setMicPaused(false);
    micNodeRef.current?.disconnect();
    micNodeRef.current = null;
    micStreamRef.current?.getTracks().forEach((t) => t.stop());
    micStreamRef.current = null;
  }, []);

  /** Decodes the entire file and runs the full-track analysis. */
  const analyzeFile = useCallback(async (file: File, ctx: AudioContext) => {
    const token = ++analysisTokenRef.current;
    const cancelled = () => token !== analysisTokenRef.current;
    setAnalysis(null);
    trackImageRef.current = null;
    setProgress(0);
    try {
      const buffer = await ctx.decodeAudioData(await file.arrayBuffer());
      if (cancelled()) return;
      const result = await analyzeBuffer(buffer, (p) => !cancelled() && setProgress(p), cancelled);
      if (!result || cancelled()) return;
      trackImageRef.current = renderSpectrogramImage(result);
      setAnalysis(result);
    } catch (e) {
      if (!cancelled()) setError(`Couldn't decode this file: ${e instanceof Error ? e.message : String(e)}`);
    } finally {
      if (!cancelled()) setProgress(null);
    }
  }, []);

  const loadFile = useCallback(
    (file: File | undefined) => {
      if (!file) return;
      if (!file.type.startsWith("audio/") && !/\.(mp3|wav|ogg|m4a|flac|aac)$/i.test(file.name)) {
        setError("That doesn't look like an audio file.");
        return;
      }
      setError(null);
      stopMic();
      resetHold();
      const { ctx, analyser } = ensureGraph();
      const audio = audioRef.current!;
      // A media element can only be wrapped by one source node, ever.
      if (!fileNodeRef.current) {
        const node = ctx.createMediaElementSource(audio);
        node.connect(analyser);
        node.connect(ctx.destination);
        fileNodeRef.current = node;
      }
      setFileUrl((old) => {
        if (old) URL.revokeObjectURL(old);
        return URL.createObjectURL(file);
      });
      setFileName(file.name);
      setSource("file");
      void analyzeFile(file, ctx);
    },
    [ensureGraph, stopMic, resetHold, analyzeFile],
  );

  const startMic = useCallback(async () => {
    setError(null);
    try {
      const { ctx, analyser } = ensureGraph();
      audioRef.current?.pause();
      stopMic();
      resetHold();
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
      });
      const node = ctx.createMediaStreamSource(stream);
      node.connect(analyser);
      micStreamRef.current = stream;
      micNodeRef.current = node;
      setSource("mic");
    } catch (e) {
      setError(e instanceof Error ? `Microphone unavailable: ${e.message}` : "Microphone unavailable.");
    }
  }, [ensureGraph, stopMic, resetHold]);

  /** Pauses / resumes the microphone without closing it (no new permission prompt). */
  const toggleMicPause = useCallback(() => {
    const node = micNodeRef.current;
    const analyser = analyserRef.current;
    if (!node || !analyser) return;
    const paused = !micPausedRef.current;
    micPausedRef.current = paused;
    setMicPaused(paused);
    micStreamRef.current?.getTracks().forEach((t) => (t.enabled = !paused));
    if (paused) node.disconnect();
    else node.connect(analyser);
  }, []);

  const stopAll = useCallback(() => {
    stopMic();
    audioRef.current?.pause();
    setSource(null);
    setPeak(null);
  }, [stopMic]);

  // Space bar: pause / play the microphone, or the loaded file.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.code !== "Space" || e.repeat) return;
      const el = e.target as HTMLElement | null;
      if (el && (el.isContentEditable || ["INPUT", "TEXTAREA", "SELECT"].includes(el.tagName))) return;
      e.preventDefault(); // no page scroll, no "click" on a focused button
      const audio = audioRef.current;
      if (source === "mic") toggleMicPause();
      else if (fileUrl && audio) {
        if (audio.paused) {
          setSource("file");
          void audio.play().catch(() => {});
        } else audio.pause();
      } else void startMic();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [source, fileUrl, toggleMicPause, startMic]);

  // Scroll wheel on the timeline views looks back in history (and forward again).
  useEffect(() => {
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const d = (Math.abs(e.deltaX) > Math.abs(e.deltaY) ? e.deltaX : e.deltaY) * 0.02;
      const tl = fileModeRef.current ? fileTimelineRef.current : liveTimelineRef.current;
      const max = tl ? tl.duration : 0;
      viewBackRef.current = Math.max(fileModeRef.current ? -max : 0, Math.min(max, viewBackRef.current + d));
    };
    const els = [activityRef.current, patternRef.current].filter((x): x is HTMLCanvasElement => !!x);
    els.forEach((el) => el.addEventListener("wheel", onWheel, { passive: false }));
    return () => els.forEach((el) => el.removeEventListener("wheel", onWheel));
  }, []);

  // Autoplay newly loaded files.
  useEffect(() => {
    if (fileUrl && source === "file") void audioRef.current?.play().catch(() => {});
  }, [fileUrl, source]);

  // Static summary chart: redraw on new analysis and on resize.
  useEffect(() => {
    const canvas = summaryRef.current;
    if (!canvas || !analysis) return;
    const redraw = () => {
      fitCanvas(canvas);
      drawSummary(canvas, analysis);
    };
    redraw();
    const ro = new ResizeObserver(redraw);
    ro.observe(canvas);
    return () => ro.disconnect();
  }, [analysis]);

  // Cleaned (k-means) spectrogram image + frequency chart.
  useEffect(() => {
    cleanImageRef.current = analysis && clustering ? renderSpectrogramImage(analysis, clustering.data, 1.3) : null;
    const canvas = cleanSummaryRef.current;
    if (!canvas || !analysis || !clustering) return;
    const redraw = () => {
      fitCanvas(canvas);
      drawClusterSummary(canvas, analysis, clustering, labels?.notes.map(labelName));
    };
    redraw();
    const ro = new ResizeObserver(redraw);
    ro.observe(canvas);
    return () => ro.disconnect();
  }, [analysis, clustering, labels]);

  // Render loop for everything that moves.
  useEffect(() => {
    let lastPeakUpdate = 0;
    let lastCluster = 0;
    let lastPush = 0;
    let lastPushPrev = 0;
    let lastBpm = 0;
    let lastInfo = 0;
    let bins: Uint8Array<ArrayBuffer> | null = null;

    const draw = (t: number) => {
      rafRef.current = requestAnimationFrame(draw);
      const dpr = window.devicePixelRatio || 1;
      const analyser = analyserRef.current;
      const ctx = ctxRef.current;
      const playing = source === "file" ? !audioRef.current?.paused : source === "mic" && !micPausedRef.current;
      const active = !!analyser && !!ctx && source !== null;
      if (active && (!bins || bins.length !== analyser.frequencyBinCount)) {
        bins = new Uint8Array(analyser.frequencyBinCount);
      }
      if (active) analyser.getByteFrequencyData(bins!);
      const binHz = (ctx?.sampleRate ?? 48000) / (analyser?.fftSize ?? 8192);

      /** Loudest bin (0..1) between two frequencies. */
      const level = (fromHz: number, toHz: number) => {
        if (!active || !bins) return 0;
        const a = Math.max(1, Math.floor(fromHz / binHz));
        const b = Math.min(bins.length - 1, Math.max(a, Math.ceil(toHz / binHz)));
        let m = 0;
        for (let i = a; i <= b; i++) if (bins[i] > m) m = bins[i];
        return m / 255;
      };

      // --- Live spectrum, with peak-hold ghosts of every frequency heard so far ---
      const spectrum = spectrumRef.current;
      if (spectrum) {
        fitCanvas(spectrum);
        const g = spectrum.getContext("2d")!;
        const W = spectrum.width;
        const H = spectrum.height;
        const plotH = H - 22 * dpr;
        g.clearRect(0, 0, W, H);
        drawFreqGrid(g, W, plotH, dpr);

        const hold = holdRef.current;
        const gap = 2 * dpr;
        const barW = W / BAR_COUNT;
        for (let i = 0; i < BAR_COUNT; i++) {
          const p0 = i / BAR_COUNT;
          const p1 = (i + 1) / BAR_COUNT;
          const v = level(hzAt(p0), hzAt(p1));
          if (playing && v > hold[i]) hold[i] = v;
          const hue = hueAt((p0 + p1) / 2);
          const x = i * barW + gap / 2;
          const w = Math.max(1, barW - gap);

          if (hold[i] > 0.01) {
            const hh = hold[i] * plotH;
            g.fillStyle = `hsl(${hue} 80% 55% / 0.2)`;
            g.fillRect(x, plotH - hh, w, hh);
            g.fillStyle = `hsl(${hue} 90% 65%)`;
            g.fillRect(x, plotH - hh, w, 1.5 * dpr);
          }

          const h = Math.max(dpr, v * plotH);
          const grad = g.createLinearGradient(0, plotH - h, 0, plotH);
          grad.addColorStop(0, `hsl(${hue} 95% ${55 + v * 15}%)`);
          grad.addColorStop(1, `hsl(${hue} 85% 30%)`);
          g.fillStyle = grad;
          g.fillRect(x, plotH - h, w, h);
        }
      }

      // --- Live scrolling spectrogram (microphone / idle) ---
      const spectro = spectroRef.current;
      if (spectro) {
        if (fitCanvas(spectro)) {
          const s = spectro.getContext("2d")!;
          s.fillStyle = BG;
          s.fillRect(0, 0, spectro.width, spectro.height);
        }
        if (active) {
          const s = spectro.getContext("2d")!;
          const SW = spectro.width;
          const SH = spectro.height;
          const step = Math.max(1, Math.round(dpr));
          s.drawImage(spectro, step, 0, SW - step, SH, 0, 0, SW - step, SH);
          const rows = Math.min(SH, 256);
          const rowH = SH / rows;
          for (let r = 0; r < rows; r++) {
            const p0 = 1 - (r + 1) / rows;
            const p1 = 1 - r / rows;
            const v = level(hzAt(p0), hzAt(p1));
            s.fillStyle = v < 0.02 ? BG : `hsl(${hueAt((p0 + p1) / 2)} 90% ${Math.round(v * v * 62)}%)`;
            s.fillRect(SW - step, Math.floor(r * rowH), step, Math.ceil(rowH));
          }
        }
      }

      // --- Live k-means: cluster the last few seconds and draw the cleaned spectrum ---
      const ring = liveRingRef.current;
      if (active && playing && t - lastPush >= 33) {
        lastPushPrev = lastPush;
        lastPush = t;
        const off = ring.next * ROWS;
        for (let r = 0; r < ROWS; r++) ring.data[off + r] = level(hzAt(r / ROWS), hzAt((r + 1) / ROWS));
        ring.next = (ring.next + 1) % LIVE_FRAMES;
        ring.filled = Math.min(LIVE_FRAMES, ring.filled + 1);

        if (source === "mic") {
          // Session clock only runs while recording, so pauses don't leave gaps.
          const tl = liveTimelineRef.current;
          liveClockRef.current += tl.times.length ? Math.min(0.1, (t - lastPushPrev) / 1000) : 0;
          const frame = ring.data.subarray(off, off + ROWS);
          const med = frameMedian(frame);
          const tonal = liveBandsRef.current.map((b) => {
            let s2 = 0;
            for (let r = b.rowLo; r <= b.rowHi; r++) s2 += frame[r];
            return { name: b.name, hz: b.hz, level: s2 / (b.rowHi - b.rowLo + 1) - med };
          });
          tl.addFrame(liveClockRef.current, frame, tonal);
          if (liveClockRef.current - lastBpm > 2) {
            lastBpm = liveClockRef.current;
            tl.updateBpm(12);
          }
        }
        lastPushPrev = t;
      }
      const liveCanvas = liveCleanRef.current;
      if (liveCanvas && t - lastCluster > 250) {
        lastCluster = t;
        fitCanvas(liveCanvas);
        if (ring.filled >= 10) {
          const frames = ring.filled;
          const liveData = ring.data.subarray(0, frames * ROWS);
          const rowMean = new Float32Array(ROWS);
          const rowMax = new Float32Array(ROWS);
          for (let i = 0; i < liveData.length; i++) {
            const r = i % ROWS;
            rowMean[r] += liveData[i] / frames;
            if (liveData[i] > rowMax[r]) rowMax[r] = liveData[i];
          }
          const liveAnalysis: Analysis = { frames, rows: ROWS, data: liveData, rowMax, rowMean, duration: 0, peaks: [] };
          const c = clusterFrequencies(liveAnalysis);
          const l = labelClusters(c.clusters.filter((x) => x.kept), c.rowMean);
          drawClusterSummary(liveCanvas, liveAnalysis, c, l.notes.map(labelName));
          setLive({ clustering: c, labels: l });
          liveBandsRef.current = laneBands(c.clusters.filter((x) => x.kept), l);
        } else {
          liveCanvas.getContext("2d")!.clearRect(0, 0, liveCanvas.width, liveCanvas.height);
        }
      }

      // --- Whole-track spectrograms (original + k-means cleaned) with playhead ---
      if (trackRef.current) drawTrack(trackRef.current, trackImageRef.current, audioRef.current);
      if (cleanTrackRef.current) drawTrack(cleanTrackRef.current, cleanImageRef.current, audioRef.current);

      // --- Instrument activity + step pattern (file: whole track; mic: whole session, scrolling) ---
      {
        const fileTl = fileModeRef.current ? fileTimelineRef.current : null;
        const tl = fileTl ?? liveTimelineRef.current;
        const audio = audioRef.current;
        const now = fileTl ? (audio?.currentTime ?? 0) : tl.duration;
        const back = viewBackRef.current;
        const stepSec = 60 / tl.bpm / 4;
        const lanes = tl.ordered().length;
        const sizeTo = (c: HTMLCanvasElement) => {
          const h = `${laneCanvasHeight(lanes)}px`;
          if (c.style.height !== h) c.style.height = h;
          fitCanvas(c);
        };
        const act = activityRef.current;
        if (act) {
          sizeTo(act);
          // Live: newest on the right. File: playhead at 75% of the window.
          const t1 = fileTl ? now + ACTIVITY_WINDOW * 0.25 - back : Math.max(ACTIVITY_WINDOW, now - back);
          const t0 = t1 - ACTIVITY_WINDOW;
          viewRef.current.t0 = t0;
          viewRef.current.t1 = t1;
          drawActivity(act, tl, t0, t1, fileTl ? now : null);
        }
        const pat = patternRef.current;
        if (pat) {
          sizeTo(pat);
          const cur = Math.floor((now - back) / stepSec);
          // Live: scrolls, newest step on the right. File: pages of 4 bars, like a sequencer.
          const first = fileTl
            ? Math.floor(Math.max(0, cur) / PATTERN_STEPS) * PATTERN_STEPS
            : Math.max(0, cur - PATTERN_STEPS + 1);
          viewRef.current.firstStep = first;
          viewRef.current.stepSec = stepSec;
          drawPattern(pat, tl, first, PATTERN_STEPS, fileTl ? Math.floor(now / stepSec) : back > 0 ? null : cur);
        }
        if (t - lastInfo > 500) {
          lastInfo = t;
          setPatternInfo((old) => {
            const next = { bpm: tl.bpm, lanes, seconds: Math.floor(tl.duration), back: Math.round(back) };
            return old && JSON.stringify(old) === JSON.stringify(next) ? old : next;
          });
        }
      }

      // --- Dominant frequency readout (throttled to keep React quiet) ---
      if (active && bins && t - lastPeakUpdate > 150) {
        lastPeakUpdate = t;
        let bi = 0;
        let bv = 0;
        for (let i = Math.ceil(20 / binHz); i < bins.length; i++) {
          if (bins[i] > bv) {
            bv = bins[i];
            bi = i;
          }
        }
        const range = analyser.maxDecibels - analyser.minDecibels;
        setPeak(bv > 8 ? { hz: bi * binHz, db: analyser.minDecibels + (bv / 255) * range } : null);
      }
    };
    rafRef.current = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(rafRef.current);
  }, [source]);

  // Tear everything down on unmount.
  useEffect(
    () => () => {
      analysisTokenRef.current++;
      stopMic();
      const ctx = ctxRef.current;
      ctxRef.current = null;
      analyserRef.current = null;
      fileNodeRef.current = null;
      if (ctx && ctx.state !== "closed") void ctx.close();
    },
    [stopMic],
  );
  useEffect(() => () => void (fileUrl && URL.revokeObjectURL(fileUrl)), [fileUrl]);

  const seek = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const audio = audioRef.current;
    if (!audio || !(audio.duration > 0)) return;
    const rect = e.currentTarget.getBoundingClientRect();
    audio.currentTime = ((e.clientX - rect.left) / rect.width) * audio.duration;
    if (audio.paused) void audio.play().catch(() => {});
  };

  const fileMode = source === "file" || (source === null && fileName !== null);
  useEffect(() => {
    fileModeRef.current = fileMode && !!fileTimeline;
    fileTimelineRef.current = fileTimeline;
    viewBackRef.current = 0;
  }, [fileMode, fileTimeline]);

  /** Click on a timeline view in file mode seeks there. */
  const seekTimeline = (e: React.MouseEvent<HTMLCanvasElement>, kind: "activity" | "pattern") => {
    const audio = audioRef.current;
    if (!fileModeRef.current || !audio || !(audio.duration > 0)) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const frac = (e.clientX - rect.left - LABEL_W) / (rect.width - LABEL_W);
    if (frac < 0) return;
    const v = viewRef.current;
    const t =
      kind === "activity"
        ? v.t0 + frac * (v.t1 - v.t0)
        : (v.firstStep + Math.floor(frac * PATTERN_STEPS)) * v.stepSec;
    audio.currentTime = Math.max(0, Math.min(audio.duration, t));
    viewBackRef.current = 0;
  };

  return (
    <main className={styles.page}>
      <header className={styles.header}>
        <h1>Audio frequency visualizer</h1>
        <p>Load a music file or listen through your microphone to see which frequencies are present.</p>
      </header>

      <section className={styles.controls}>
        <div
          className={`${styles.drop} ${dragging ? styles.dropActive : ""} ${source === "file" ? styles.selected : ""}`}
          onClick={() => fileInputRef.current?.click()}
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragging(false);
            loadFile(e.dataTransfer.files[0]);
          }}
          role="button"
          tabIndex={0}
          onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && fileInputRef.current?.click()}
        >
          <strong>{fileName ?? "Upload an audio file"}</strong>
          <span>{fileName ? "Click or drop to replace" : "Drop an MP3, WAV, OGG… here, or click to browse"}</span>
          <input
            ref={fileInputRef}
            type="file"
            accept="audio/*,.mp3,.wav,.ogg,.m4a,.flac,.aac"
            hidden
            onChange={(e) => {
              loadFile(e.target.files?.[0]);
              e.target.value = "";
            }}
          />
        </div>

        <div className={styles.side}>
          <button
            className={`${styles.btn} ${source === "mic" ? styles.btnLive : ""}`}
            onClick={source === "mic" ? stopAll : startMic}
          >
            {source === "mic" ? "● Stop microphone" : "Use microphone"}
          </button>
          {source === "mic" && (
            <button className={styles.btnGhost} onClick={toggleMicPause}>
              {micPaused ? "▶ Resume (Space)" : "❚❚ Pause (Space)"}
            </button>
          )}
          {source === "file" && (
            <button className={styles.btnGhost} onClick={stopAll}>
              Stop
            </button>
          )}
        </div>
      </section>

      <audio
        ref={audioRef}
        src={fileUrl ?? undefined}
        controls
        className={styles.audio}
        style={{ display: fileUrl && fileMode ? "block" : "none" }}
      />

      {error && <p className={styles.error}>{error}</p>}

      {fileMode && (
        <>
          <section className={styles.card}>
            <div className={styles.cardHead}>
              <h2>Whole track</h2>
              <span className={styles.readout}>
                {progress !== null
                  ? `Analysing… ${Math.round(progress * 100)}%`
                  : "time →, frequency ↑ (log), brightness = loudness · click to seek"}
              </span>
            </div>
            <div className={styles.spectroWrap}>
              <FreqAxis />
              <canvas ref={trackRef} className={styles.track} onClick={seek} />
            </div>
            {progress !== null && (
              <div className={styles.progress}>
                <div style={{ width: `${progress * 100}%` }} />
              </div>
            )}
            {analysis && (
              <div className={styles.timeAxis}>
                <span>0:00</span>
                <span>{formatTime(analysis.duration / 2)}</span>
                <span>{formatTime(analysis.duration)}</span>
              </div>
            )}
          </section>

          <section className={styles.card}>
            <div className={styles.cardHead}>
              <h2>Frequencies in this track</h2>
              <span className={styles.readout}>solid = average level · outline = loudest it ever got</span>
            </div>
            {analysis ? (
              <>
                <canvas ref={summaryRef} className={styles.spectrum} />
                {analysis.peaks.length > 0 && (
                  <ol className={styles.peaks}>
                    {analysis.peaks.map((p, i) => (
                      <li key={i}>
                        <i style={{ background: `hsl(${hueAt(logPos(p.hz))} 90% 58%)` }} />
                        <b>{i + 1}</b> {formatPeakHz(p.hz)} <em>{noteName(p.hz)}</em>
                        <small>{i === 0 ? "strongest" : `${Math.round(p.db) || 0} dB`}</small>
                      </li>
                    ))}
                  </ol>
                )}
              </>
            ) : (
              <div className={styles.placeholder}>{progress !== null ? "Analysing the whole file…" : "—"}</div>
            )}
          </section>

          {analysis && clustering && (
            <section className={styles.card}>
              <div className={styles.cardHead}>
                <h2>Cleaned with k-means</h2>
                <span className={styles.readout}>
                  <ClusterSummaryText c={clustering} />
                </span>
              </div>
              <div className={styles.spectroWrap}>
                <FreqAxis />
                <canvas ref={cleanTrackRef} className={styles.track} onClick={seek} />
              </div>
              <div className={styles.timeAxis}>
                <span>0:00</span>
                <span>{formatTime(analysis.duration / 2)}</span>
                <span>{formatTime(analysis.duration)}</span>
              </div>
              <canvas ref={cleanSummaryRef} className={`${styles.spectrum} ${styles.gapTop}`} />
              {labels && <MusicPanel clusters={clustering.clusters.filter((c) => c.kept)} labels={labels} />}
              <p className={styles.hint}>
                Each point is compared with nearby frequencies and the same moment in time, which strips broadband
                hiss and clicks. 2-means on what stands out separates signal from noise; k-means on log-frequency
                groups the signal into bands. The number of bands is automatic: k-means starts from the spectral
                peaks, each k is scored by silhouette (how close frequencies are to their own band versus the nearest
                other), and the largest k that stays well separated with centres ≥1 semitone apart wins. Bands are then
                labelled: overtones (n× a note that rises and falls with it), instrument candidates by playable range
                and timbre, and the key by correlating the note profile with the 24 major/minor key profiles.
              </p>
            </section>
          )}
        </>
      )}

      <section className={styles.card}>
        <div className={styles.cardHead}>
          <h2>Pattern</h2>
          <span className={styles.readout}>
            {patternInfo ? `${patternInfo.bpm} BPM · 1 step = 16th note` : ""}
            {source === "mic" && micPaused ? " · paused" : ""}
            {patternInfo && patternInfo.back !== 0 && (
              <button className={styles.linkBtn} onClick={() => (viewBackRef.current = 0)}>
                {fileMode ? "Back to playhead" : "Back to live"}
              </button>
            )}
          </span>
        </div>
        <canvas
          ref={patternRef}
          className={styles.lanes}
          onClick={(e) => seekTimeline(e, "pattern")}
        />
        <p className={styles.hint}>
          {fileMode
            ? "Each row is an instrument, each cell a 16th-note step; lit cells are where it plays. Pages follow the playhead — scroll to browse, click to jump."
            : "Each row is an instrument, each cell a 16th-note step. It keeps recording the whole session — scroll to look back. Space pauses / resumes the microphone."}
        </p>
      </section>

      <section className={styles.card}>
        <div className={styles.cardHead}>
          <h2>Instrument activity</h2>
          <span className={styles.readout}>
            {patternInfo
              ? `${patternInfo.lanes} lanes · ${Math.floor(patternInfo.seconds / 60)}:${String(patternInfo.seconds % 60).padStart(2, "0")} recorded${patternInfo.back > 0 ? ` · viewing ${patternInfo.back}s back` : ""}`
              : ""}
          </span>
        </div>
        <canvas
          ref={activityRef}
          className={styles.lanes}
          onClick={(e) => seekTimeline(e, "activity")}
        />
        <p className={styles.hint}>
          How loud each instrument is over time (last {ACTIVITY_WINDOW} s). Drums are detected from sudden jumps in
          their frequency band; instruments from the k-means clusters and their labels.
        </p>
      </section>

      <section className={styles.card}>
        <div className={styles.cardHead}>
          <h2>Live spectrum</h2>
          <span className={styles.readout}>
            {source === null
              ? "Idle"
              : peak
                ? `Dominant: ${formatPeakHz(peak.hz)} · ${peak.db.toFixed(0)} dB`
                : "Listening…"}
            <button className={styles.linkBtn} onClick={resetHold}>
              Reset history
            </button>
          </span>
        </div>
        <canvas ref={spectrumRef} className={styles.spectrum} />
        <p className={styles.hint}>Faded bars with a cap line hold the loudest level each frequency has reached so far.</p>
      </section>

      <section className={styles.card}>
        <div className={styles.cardHead}>
          <h2>Live spectrum — cleaned with k-means</h2>
          <span className={styles.readout}>
            {live ? (
              <>
                last ~5 s · <ClusterSummaryText c={live.clustering} />
              </>
            ) : (
              "play a file or use the microphone"
            )}
          </span>
        </div>
        <canvas ref={liveCleanRef} className={styles.spectrum} />
        {live && (
          <MusicPanel clusters={live.clustering.clusters.filter((c) => c.kept)} labels={live.labels} />
        )}
        <p className={styles.hint}>
          Grey = raw average of the last few seconds; colour = only the frequency clusters k-means kept, with noise
          and weak clusters cancelled. Shaded columns are the kept bands.
        </p>
      </section>

      {!fileMode && (
        <section className={styles.card}>
          <div className={styles.cardHead}>
            <h2>Live spectrogram</h2>
            <span className={styles.readout}>time →, frequency ↑ (log), brightness = loudness</span>
          </div>
          <div className={styles.spectroWrap}>
            <FreqAxis />
            <canvas ref={spectroRef} className={styles.spectro} />
          </div>
        </section>
      )}

      <div className={styles.legend}>
        {(
          [
            ["Sub-bass", 40],
            ["Bass", 150],
            ["Low-mid", 500],
            ["Mid", 1500],
            ["High-mid", 4000],
            ["Treble", 12000],
          ] as const
        ).map(([label, hz]) => (
          <span key={label}>
            <i style={{ background: `hsl(${hueAt(logPos(hz))} 90% 55%)` }} />
            {label}
          </span>
        ))}
      </div>
    </main>
  );
}

function FreqAxis() {
  return (
    <div className={styles.spectroAxis}>
      {[20000, 5000, 1000, 200, 50].map((hz) => (
        <span key={hz} style={{ top: `${(1 - logPos(hz)) * 100}%` }}>
          {formatHz(hz)}
        </span>
      ))}
    </div>
  );
}

function labelName(n: MusicLabels["notes"][number]) {
  return n.harmonicOf !== null ? `overtone ×${n.harmonicNumber}` : (n.instruments[0] ?? "");
}

function ClusterSummaryText({ c }: { c: Clustering }) {
  return (
    <>
      auto k={c.chosenK} (silhouette {c.silhouette.toFixed(2)}) · kept {c.keep}/{c.k} bands ·{" "}
      {Math.round(c.keptShare * 100)}% of energy
    </>
  );
}

/** Key, likely instruments, and a labelled list of the kept frequency clusters. */
function MusicPanel({ clusters, labels }: { clusters: FreqCluster[]; labels: MusicLabels }) {
  const { key, instruments, notes } = labels;
  const keyConfidence = !key ? null : key.r > 0.75 && key.margin > 0.05 ? "clear" : key.r > 0.5 ? "likely" : "weak";
  return (
    <div className={styles.music}>
      <div className={styles.musicRow}>
        <span className={styles.musicLabel}>Key</span>
        {key ? (
          <span>
            <b className={styles.keyName}>{key.key}</b>{" "}
            <small>
              {keyConfidence} · r={key.r.toFixed(2)} · next: {key.runnerUp}
            </small>
          </span>
        ) : (
          <small>not enough pitched notes yet</small>
        )}
      </div>
      <div className={styles.musicRow}>
        <span className={styles.musicLabel}>Instruments</span>
        <span className={styles.chips}>
          {instruments.length === 0 && <small>—</small>}
          {instruments.map((ins) => (
            <span key={ins.name} className={styles.chip}>
              {ins.name} <small>{Math.round(ins.score * 100)}%</small>
            </span>
          ))}
        </span>
      </div>
      <ol className={styles.peaks}>
        {clusters.map((c, i) => {
          const n = notes[i];
          return (
            <li key={i} title={n.instruments.join(", ")}>
              <i style={{ background: `hsl(${hueAt(logPos(c.hz))} 90% 58%)` }} />
              <b>{i + 1}</b> {formatPeakHz(c.hz)} <em>{noteName(c.hz)}</em>
              <span className={styles.tag}>
                {n.harmonicOf !== null ? `overtone ×${n.harmonicNumber} of #${n.harmonicOf + 1}` : (n.instruments[0] ?? n.timbre)}
              </span>
              <small>{Math.round(c.share * 100)}%</small>
            </li>
          );
        })}
      </ol>
    </div>
  );
}
