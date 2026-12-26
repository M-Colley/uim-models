import { initJsPsych } from "jspsych";
import "jspsych/css/jspsych.css";
import "./style.css";
import { CONFIG } from "./config.js";
import { buildTimeline } from "./session.js";
import { loadImages } from "./stimuli.js";

const query = new URLSearchParams(location.search);
const pid = crypto.randomUUID().slice(0, 8);
const images = await loadImages();
const lists = CONFIG.durations.length * Math.floor(images.length / CONFIG.imagesPerSession);
const list = Number(query.get("list") ?? crypto.getRandomValues(new Uint32Array(1))[0] % lists);
const seed = query.get("seed") ?? pid;

const jsPsych = initJsPsych();

/** Send the session to the local server. Offer a download if that fails. */
async function save() {
  const body = jsPsych.data.get().json();
  try {
    const response = await fetch(`/save/${pid}`, { method: "POST", body });
    if (!response.ok) throw new Error(response.statusText);
  } catch {
    jsPsych.data.get().localSave("json", `${pid}.json`);
  }
}

const timeline = buildTimeline(jsPsych, { images, list, seed, pid, save });
jsPsych.run(timeline);
