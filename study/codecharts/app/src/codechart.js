// Seeded code chart: generation and mapping from a reported code to a position.
import seedrandom from "seedrandom";
import { CONFIG } from "./config.js";

// No B/8, D/O/Q/0, G/6, I/L/1, S/5, Z/2, or N/M and U/V pairs.
export const LETTERS = "ACEFHJKMPRTVWXY";
export const DIGITS = "23456789";
export const FONT_PX = 16;
const CODE_WIDTH = 30; // approximate width of three monospace characters at FONT_PX

/** Jittered grid with one unique code per cell, in image coordinates. */
export function makeChart(seed, width, height) {
  const rng = seedrandom(seed);
  const pick = (chars) => chars[Math.floor(rng() * chars.length)];
  const nx = Math.max(1, Math.round(width / CONFIG.cell.width));
  const ny = Math.max(1, Math.round(height / CONFIG.cell.height));
  const [cw, ch] = [width / nx, height / ny];
  const jx = Math.max(0, (cw - CODE_WIDTH) / 2 - 2);
  const jy = Math.max(0, (ch - FONT_PX) / 2 - 2);
  const used = new Set();
  const cells = [];
  for (let row = 0; row < ny; row++) {
    for (let col = 0; col < nx; col++) {
      let code;
      do {
        code = pick(LETTERS) + pick(DIGITS) + pick(DIGITS);
      } while (used.has(code));
      used.add(code);
      cells.push({
        code,
        x: Math.round((col + 0.5) * cw + (2 * rng() - 1) * jx),
        y: Math.round((row + 0.5) * ch + (2 * rng() - 1) * jy),
      });
    }
  }
  return cells;
}

export const normalizeCode = (text) => String(text ?? "").replace(/\s/g, "").toUpperCase();

/** Centre of the reported code in image coordinates, or null if the chart lacks it. */
export function locate(cells, reported) {
  const cell = cells.find((c) => c.code === normalizeCode(reported));
  return cell ? { x: cell.x, y: cell.y } : null;
}

/** Image coordinates to viewport pixels, given the image's rectangle on screen. */
export function toScreen(point, rect, scale) {
  return { x: rect.left + point.x * scale, y: rect.top + point.y * scale };
}

export function chartSvg(cells, width, height) {
  const text = cells
    .map((c) => `<text x="${c.x}" y="${c.y}">${c.code}</text>`)
    .join("");
  return (
    `<svg viewBox="0 0 ${width} ${height}" width="100%" height="100%" ` +
    `font-family="Consolas, Menlo, monospace" font-size="${FONT_PX}" fill="#404040" ` +
    `text-anchor="middle" dominant-baseline="central">${text}</svg>`
  );
}
