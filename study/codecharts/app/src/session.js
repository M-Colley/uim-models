// Builds the jsPsych timeline of one session.
import callFunction from "@jspsych/plugin-call-function";
import fullscreen from "@jspsych/plugin-fullscreen";
import htmlButtonResponse from "@jspsych/plugin-html-button-response";
import surveyHtmlForm from "@jspsych/plugin-survey-html-form";
import seedrandom from "seedrandom";
import { CONFIG } from "./config.js";
import { sessionParts, shuffle } from "./design.js";
import * as pages from "./pages.js";
import CodeChart from "./plugin-codechart.js";
import { placeholders, sentinel } from "./stimuli.js";

const screen = (html, button = "Continue") => ({
  type: htmlButtonResponse,
  stimulus: `<div class="page">${html}</div>`,
  choices: [button],
});

const form = (preamble, html, phase) => ({
  type: surveyHtmlForm,
  preamble: `<div class="page">${preamble}</div>`,
  html: `<div class="page">${html}</div>`,
  button_label: "Continue",
  data: { phase },
});

export function buildTimeline(jsPsych, { images, list, seed, pid, save }) {
  jsPsych.data.addProperties({ participant: pid, list, seed, app_version: CONFIG.version });
  const rng = seedrandom(`${seed}-order`);

  const trial = (stimulus, duration, phase, part, index, feedback = false) => ({
    type: CodeChart,
    stimulus,
    duration,
    feedback,
    chart_seed: `${seed}-${phase}-${part}-${index}`,
    data: { phase, part, index },
    simulation_options: { mode: "visual" },
  });
  const validation = (phase, part, index, feedback) =>
    trial(sentinel(`${seed}-${phase}-${part}-${index}`), CONFIG.sentinelMs, phase, part, index, feedback);

  // Practice repeats until the validation image is reported correctly.
  let attempts = 0;
  const practice = {
    timeline: [
      ...placeholders(3).map((p, i) =>
        trial(p, CONFIG.durations[i], "practice", 0, i, false),
      ),
      validation("practice", 0, 3, true),
    ],
    loop_function: (data) => {
      attempts += 1;
      const passed = data.values().at(-1).sentinel_hit;
      return !passed && attempts < CONFIG.practiceMaxAttempts;
    },
  };
  const practiceGate = {
    type: callFunction,
    func: () => {
      const last = jsPsych.data.get().filter({ phase: "practice" }).values().at(-1);
      if (!last.sentinel_hit) jsPsych.abortExperiment(pages.practiceFailed);
    },
  };

  const main = sessionParts(images, list, seed).flatMap((set, p) => {
    const items = shuffle([...set, ...Array(CONFIG.sentinelsPerPart).fill(null)], rng);
    const trials = items.map((item, i) =>
      item ? trial(item.image, item.duration, "main", p, i) : validation("sentinel", p, i),
    );
    return [screen(pages.partStart(p), "Start"), ...trials];
  });

  return [
    form(pages.information, pages.consent, "consent"),
    {
      type: fullscreen,
      fullscreen_mode: true,
      message: `<div class="page">${pages.screenCheck}</div>`,
    },
    {
      type: callFunction,
      func: () => {
        const { frame, minScale } = CONFIG;
        const scale = Math.min(window.innerWidth / frame.width, window.innerHeight / frame.height);
        if (scale < minScale) jsPsych.abortExperiment(pages.screenTooSmall);
        return { width: window.innerWidth, height: window.innerHeight, dpr: window.devicePixelRatio };
      },
      data: { phase: "screen" },
    },
    screen(pages.instructions, "Start practice"),
    practice,
    practiceGate,
    ...main,
    form("<h2>About you</h2>", pages.demographics, "demographics"),
    { type: fullscreen, fullscreen_mode: false },
    { type: callFunction, async: true, func: (done) => save().then(done) },
    screen(pages.debriefing(pid), "Finish"),
  ];
}
