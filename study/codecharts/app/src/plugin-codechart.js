// One trial: fixation cross, image, code chart, code entry.
// Phases change on animation frames so that the achieved durations can be logged.
import { ParameterType } from "jspsych";
import { chartSvg, locate, makeChart, normalizeCode, toScreen } from "./codechart.js";
import { CONFIG } from "./config.js";

const info = {
  name: "codechart",
  version: CONFIG.version,
  parameters: {
    stimulus: { type: ParameterType.OBJECT, default: undefined },
    duration: { type: ParameterType.INT, default: undefined },
    chart_seed: { type: ParameterType.STRING, default: undefined },
    feedback: { type: ParameterType.BOOL, default: false },
  },
  data: {},
};

/** Resolve on the first frame at least `ms` (minus half a frame) after `start`. */
function waitFrames(ms, start, frames) {
  return new Promise((resolve) => {
    let last = start;
    const tick = (now) => {
      const delta = now - last;
      last = now;
      frames.push(delta);
      if (now - start >= ms - delta / 2) resolve(now);
      else requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  });
}

const nextFrame = () => new Promise((resolve) => requestAnimationFrame(resolve));
const round = (v) => Math.round(v * 10) / 10;

export function outcome(trial, cells, response) {
  const gaze = locate(cells, response);
  const { target } = trial.stimulus;
  return {
    stimulus_id: trial.stimulus.id,
    category: trial.stimulus.category,
    image_width: trial.stimulus.width,
    image_height: trial.stimulus.height,
    duration: trial.duration,
    chart_seed: trial.chart_seed,
    chart: cells,
    response: normalizeCode(response),
    code_valid: gaze !== null,
    gaze,
    sentinel_hit: target
      ? gaze !== null && Math.hypot(gaze.x - target.x, gaze.y - target.y) <= CONFIG.hitRadius
      : null,
  };
}

export default class CodeChartPlugin {
  static info = info;

  constructor(jsPsych) {
    this.jsPsych = jsPsych;
  }

  // Returns nothing: jsPsych would end the trial when a returned promise resolves.
  trial(element, trial) {
    this.run(element, trial);
  }

  async run(element, trial, onEntry) {
    const { frame, fixationMs, chartMs } = CONFIG;
    const { stimulus, duration } = trial;
    const scale = Math.min(1, window.innerWidth / frame.width, window.innerHeight / frame.height);
    const cells = makeChart(trial.chart_seed, stimulus.width, stimulus.height);
    let interrupted = false;
    const flag = () => (interrupted = true);
    const events = ["blur", "resize"];
    events.forEach((e) => window.addEventListener(e, flag));

    element.innerHTML =
      `<div class="frame" style="width:${frame.width * scale}px;height:${frame.height * scale}px">` +
      `<div class="cross">+</div><div class="box" hidden style="` +
      `width:${stimulus.width * scale}px;height:${stimulus.height * scale}px">` +
      `<img alt="" src="${stimulus.src}"></div></div>`;
    const cross = element.querySelector(".cross");
    const box = element.querySelector(".box");
    const img = box.querySelector("img");
    await img.decode?.();

    const frames = [];
    const t0 = await nextFrame();
    const imageOn = await waitFrames(fixationMs, t0, frames);
    cross.hidden = true;
    box.hidden = false;
    const rect = box.getBoundingClientRect();
    const chartOn = await waitFrames(duration, imageOn, frames);
    box.innerHTML = chartSvg(cells, stimulus.width, stimulus.height);
    const chartOff = await waitFrames(chartMs, chartOn, frames);
    events.forEach((e) => window.removeEventListener(e, flag));

    element.innerHTML =
      `<form class="entry"><label>Type the code that you saw last.<br>` +
      `<input name="code" maxlength="3" autocomplete="off" spellcheck="false" required></label>` +
      `<p><button type="submit">Continue</button> ` +
      `<button type="button" class="none">I did not see a code</button></p></form>`;
    const form = element.querySelector("form");
    const input = form.querySelector("input");
    input.focus();
    const entryOn = performance.now();

    const finish = (response) => {
      const data = {
        ...outcome(trial, cells, response),
        rt: Math.round(performance.now() - entryOn),
        scale,
        image_rect: {
          left: rect.left,
          top: rect.top,
          width: rect.width,
          height: rect.height,
        },
        fixation_ms: round(imageOn - t0),
        image_ms: round(chartOn - imageOn),
        chart_ms: round(chartOff - chartOn),
        frame_ms_median: round([...frames].sort((a, b) => a - b)[frames.length >> 1]),
        frame_ms_max: round(Math.max(...frames)),
        interrupted,
      };
      data.gaze_screen = data.gaze && toScreen(data.gaze, rect, scale);
      const done = () => this.jsPsych.finishTrial(data);
      if (!trial.feedback) return done();
      element.innerHTML = `<p>${data.sentinel_hit === false ? "That code was far from the face. Look at the face until it disappears." : "Recorded."}</p>`;
      this.jsPsych.pluginAPI.setTimeout(done, 2000);
    };

    form.addEventListener("submit", (event) => {
      event.preventDefault();
      finish(input.value);
    });
    form.querySelector(".none").addEventListener("click", () => finish(""));
    onEntry?.(form, cells);
  }

  simulate(trial, mode, options, onLoad) {
    // A simulated participant reads the code nearest to the target or to a random point.
    const answer = (cells) => {
      const p = trial.stimulus.target ?? {
        x: Math.random() * trial.stimulus.width,
        y: Math.random() * trial.stimulus.height,
      };
      const d = (c) => Math.hypot(c.x - p.x, c.y - p.y);
      return cells.reduce((best, c) => (d(c) < d(best) ? c : best)).code;
    };
    if (mode !== "visual") {
      const cells = makeChart(trial.chart_seed, trial.stimulus.width, trial.stimulus.height);
      this.jsPsych.finishTrial({ ...outcome(trial, cells, answer(cells)), ...options?.data });
      return;
    }
    this.run(this.jsPsych.getDisplayElement(), trial, (form, cells) => {
      this.jsPsych.pluginAPI.setTimeout(() => {
        form.querySelector("input").value = answer(cells);
        form.requestSubmit();
      }, 50);
    });
    onLoad();
  }
}
