/**
 * Light / dark theme. The page reads CSS variables (see app/globals.css, keyed
 * on <html data-theme>), and canvas drawing code reads the matching palette
 * from `palette()` on every frame, so a toggle repaints everything.
 */

export type Theme = "dark" | "light";

export interface Palette {
  dark: boolean;
  /** Plot surface (spectrograms, step grid). */
  bg: string;
  bgRgb: [number, number, number];
  grid: string;
  axis: string;
  text: string;
  textStrong: string;
  labelBg: string;
  stripeA: string;
  stripeB: string;
  cellA: string;
  cellB: string;
  cellEmpty: string;
  playhead: string;
  /** Veil over the part of a track not played yet. */
  unplayed: string;
  /** Original (pre-cleaning) average level. */
  ghost: string;
  cancelledBand: string;
  marker: string;
  /** Lightness (%) for coloured fills: base and range added by intensity. */
  fillL: number;
  fillRange: number;
}

const DARK: Palette = {
  dark: true,
  bg: "#07090d",
  bgRgb: [7, 9, 13],
  grid: "rgba(255,255,255,0.07)",
  axis: "#7c8496",
  text: "#c9ced8",
  textStrong: "#e7eaf0",
  labelBg: "#1b1f27",
  stripeA: "rgba(255,255,255,0.035)",
  stripeB: "rgba(255,255,255,0.015)",
  cellA: "#363b46",
  cellB: "#2a2e37",
  cellEmpty: "#14171d",
  playhead: "#ffffff",
  unplayed: "rgba(7,9,13,0.35)",
  ghost: "rgba(140,150,170,0.22)",
  cancelledBand: "rgba(255,255,255,0.025)",
  marker: "rgba(231,234,240,0.55)",
  fillL: 40,
  fillRange: 22,
};

const LIGHT: Palette = {
  dark: false,
  bg: "#ffffff",
  bgRgb: [255, 255, 255],
  grid: "rgba(20,30,50,0.09)",
  axis: "#6a7284",
  text: "#3a4253",
  textStrong: "#141a26",
  labelBg: "#eef1f6",
  stripeA: "rgba(20,30,50,0.04)",
  stripeB: "rgba(20,30,50,0.015)",
  cellA: "#dfe3ea",
  cellB: "#cfd5df",
  cellEmpty: "#f4f6f9",
  playhead: "#141a26",
  unplayed: "rgba(255,255,255,0.45)",
  ghost: "rgba(90,100,120,0.2)",
  cancelledBand: "rgba(20,30,50,0.035)",
  marker: "rgba(20,26,38,0.45)",
  fillL: 42,
  fillRange: 12,
};

export function currentTheme(): Theme {
  if (typeof document === "undefined") return "dark";
  return document.documentElement.dataset.theme === "light" ? "light" : "dark";
}

export function palette(): Palette {
  return currentTheme() === "light" ? LIGHT : DARK;
}

const STORAGE_KEY = "visualizer-theme";

/** Saved choice, else the system preference. */
export function initialTheme(): Theme {
  try {
    const saved = localStorage.getItem(STORAGE_KEY);
    if (saved === "light" || saved === "dark") return saved;
  } catch {
    /* storage unavailable */
  }
  return window.matchMedia?.("(prefers-color-scheme: light)").matches ? "light" : "dark";
}

export function applyTheme(theme: Theme) {
  document.documentElement.dataset.theme = theme;
  // The explicit choice overrides the media-query variants of the meta tag.
  document
    .querySelectorAll('meta[name="theme-color"]')
    .forEach((m) => m.setAttribute("content", theme === "light" ? "#f5f7fb" : "#0b0d12"));
  try {
    localStorage.setItem(STORAGE_KEY, theme);
  } catch {
    /* storage unavailable */
  }
}

/** Inline script for <head>: sets data-theme before first paint (no flash). */
export const THEME_BOOT_SCRIPT = `try{var t=localStorage.getItem("${STORAGE_KEY}");if(t!=="light"&&t!=="dark")t=matchMedia("(prefers-color-scheme: light)").matches?"light":"dark";document.documentElement.dataset.theme=t}catch(e){}`;
