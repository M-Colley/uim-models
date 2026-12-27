import { describe, expect, it } from "vitest";
import { DIGITS, LETTERS, locate, makeChart, toScreen } from "../src/codechart.js";
import { CONFIG } from "../src/config.js";
import { sessionParts } from "../src/design.js";
import { placeholders } from "../src/stimuli.js";

const chart = makeChart("seed-1", 1000, 700);

describe("makeChart", () => {
  it("is reproducible from the seed", () => {
    expect(makeChart("seed-1", 1000, 700)).toEqual(chart);
    expect(makeChart("seed-2", 1000, 700)).not.toEqual(chart);
  });

  it("uses unique codes without look-alike characters", () => {
    const pattern = new RegExp(`^[${LETTERS}][${DIGITS}]{2}$`);
    expect(new Set(chart.map((c) => c.code)).size).toBe(chart.length);
    for (const { code } of chart) expect(code).toMatch(pattern);
    expect(LETTERS + DIGITS).not.toMatch(/[BDGILNOQSUZ01]/);
  });

  it.each([
    [1000, 700],
    [340, 700],
    [500, 700],
  ])("covers a %i x %i image without overlapping codes", (width, height) => {
    const cells = makeChart("x", width, height);
    for (const c of cells) {
      expect(c.x).toBeGreaterThanOrEqual(15);
      expect(c.x).toBeLessThanOrEqual(width - 15);
      expect(c.y).toBeGreaterThanOrEqual(8);
      expect(c.y).toBeLessThanOrEqual(height - 8);
      const overlaps = cells.filter((o) => Math.abs(o.x - c.x) < 30 && Math.abs(o.y - c.y) < 16);
      expect(overlaps).toHaveLength(1);
    }
    // No image point is far from a code.
    for (let x = 0; x <= width; x += 20) {
      for (let y = 0; y <= height; y += 20) {
        expect(Math.min(...cells.map((c) => Math.hypot(c.x - x, c.y - y)))).toBeLessThan(120);
      }
    }
  });
});

describe("mapping from code to position", () => {
  it("returns the position of every code, ignoring case and spaces", () => {
    for (const { code, x, y } of chart) {
      expect(locate(chart, ` ${code.toLowerCase()} `)).toEqual({ x, y });
    }
  });

  it("returns null for unknown or empty codes", () => {
    for (const code of ["", "B11", null]) expect(locate(chart, code)).toBeNull();
  });

  it("maps image coordinates to the screen", () => {
    expect(toScreen({ x: 100, y: 50 }, { left: 10, top: 20 }, 0.8)).toEqual({ x: 90, y: 60 });
  });
});

describe("assignment", () => {
  const { durations, rotation, imagesPerSession, parts } = CONFIG;
  const count = (items, item) => items.filter((x) => x === item).length;

  it("shows each image once per session and through the whole rotation across lists", () => {
    const images = placeholders(2 * imagesPerSession);
    const seen = new Map(images.map((image) => [image.id, []]));
    for (let list = 0; list < 2 * rotation.length; list++) {
      const trials = sessionParts(images, list, `p${list}`).flat();
      expect(new Set(trials.map((t) => t.image.id)).size).toBe(imagesPerSession);
      for (const { image, duration } of trials) seen.get(image.id).push(duration);
    }
    for (const shown of seen.values()) expect(shown.sort((x, y) => x - y)).toEqual(rotation);
  });

  it("gives each part the same mix of durations", () => {
    const session = sessionParts(placeholders(imagesPerSession), 0, "p");
    expect(session).toHaveLength(parts);
    for (const part of session) {
      const shown = part.map((t) => t.duration);
      for (const duration of durations) {
        const share = count(rotation, duration) / rotation.length;
        expect(count(shown, duration)).toBe((share * imagesPerSession) / parts);
      }
      const changes = shown.filter((d, i) => i > 0 && d !== shown[i - 1]).length;
      expect(changes).toBeGreaterThan(durations.length);
    }
  });

  it("balances the categories within each duration of a session", () => {
    const images = placeholders(imagesPerSession);
    const categories = [...new Set(images.map((image) => image.category))];
    for (let list = 0; list < rotation.length; list++) {
      const trials = sessionParts(images, list, "p").flat();
      for (const duration of durations) {
        const shown = trials.filter((t) => t.duration === duration).map((t) => t.image.category);
        const counts = categories.map((category) => count(shown, category));
        expect(Math.max(...counts) - Math.min(...counts)).toBeLessThanOrEqual(2);
      }
    }
  });
});
