// @vitest-environment jsdom
// One full session in the simulation mode of jsPsych. Image trials run visually, so the
// plugin draws, times, and collects codes. Writes data/simulated.json.
import { mkdirSync, writeFileSync } from "node:fs";
import { initJsPsych } from "jspsych";
import { afterAll, beforeAll, expect, it, vi } from "vitest";
import { CONFIG } from "../src/config.js";
import { locate, makeChart } from "../src/codechart.js";
import { buildTimeline } from "../src/session.js";
import { placeholders } from "../src/stimuli.js";

beforeAll(() => {
  vi.useFakeTimers();
  HTMLImageElement.prototype.decode = () => Promise.resolve();
  window.scrollTo = () => {};
});
afterAll(() => vi.useRealTimers());

// survey-html-form has no simulate method, so the test ticks and submits the forms.
function answerForm() {
  const form = document.querySelector("#jspsych-survey-html-form");
  if (!form) return;
  for (const box of form.querySelectorAll("input[type=checkbox]")) box.checked = true;
  for (const select of form.querySelectorAll("select")) select.selectedIndex = 1;
  form.querySelector("[type=submit]").click();
}

it("runs a full session and records each trial", async () => {
  const jsPsych = initJsPsych();
  const save = vi.fn(() => Promise.resolve());
  const images = placeholders(CONFIG.imagesPerSession);
  const timeline = buildTimeline(jsPsych, { images, list: 0, seed: "test", pid: "00000000", save });

  let finished = false;
  jsPsych.simulate(timeline, "data-only").then(() => (finished = true));
  for (let i = 0; i < 2000 && !finished; i++) {
    answerForm();
    await vi.advanceTimersByTimeAsync(1000);
  }
  expect(finished).toBe(true);
  expect(save).toHaveBeenCalledOnce();

  const rows = jsPsych.data.get().values();
  const main = rows.filter((r) => r.phase === "main");
  const sentinels = rows.filter((r) => r.phase === "sentinel");
  expect(main).toHaveLength(CONFIG.imagesPerSession);
  expect(new Set(main.map((r) => r.stimulus_id)).size).toBe(CONFIG.imagesPerSession);
  expect(sentinels).toHaveLength(CONFIG.sentinelsPerPart * CONFIG.parts);
  expect(sentinels.every((r) => r.sentinel_hit)).toBe(true);
  for (const r of main) {
    expect(r.gaze).toEqual(locate(r.chart, r.response));
    expect(makeChart(r.chart_seed, r.image_width, r.image_height)).toEqual(r.chart);
    expect(Math.abs(r.image_ms - r.duration)).toBeLessThan(20);
    expect(Math.abs(r.chart_ms - CONFIG.chartMs)).toBeLessThan(20);
  }

  mkdirSync("data", { recursive: true });
  writeFileSync("data/simulated.json", jsPsych.data.get().json());
});
