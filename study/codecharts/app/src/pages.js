// Participant-facing text. information_sheet.md and consent.md hold the full drafts.
import { CONFIG } from "./config.js";

export const information = `
<h1>Where do people look at user interfaces?</h1>
<p>Researchers at [UNIVERSITY] run this study. Ethics approval: [ETHICS ID]. Contact: [CONTACT].</p>
<p>You see screenshots and posters for a few seconds each. After each image you type a code.
The study takes about [DURATION] minutes. You receive [PAYMENT].</p>
<p>Please read the <a href="[INFORMATION SHEET URL]" target="_blank">information sheet</a> first.</p>
<p>If you do not wish to take part, close this window. Nothing is stored.</p>`;

const agree = (name, text) =>
  `<p><label><input type="checkbox" name="${name}" required> ${text}</label></p>`;

export const consent = [
  agree("adult", "I am 18 or older and have normal or corrected-to-normal vision."),
  agree("read", "I have read the information sheet and could ask questions."),
  agree(
    "voluntary",
    "I take part voluntarily. I can stop at any time without giving a reason.",
  ),
  agree(
    "withdraw",
    "I can ask for deletion with my participant code until [WITHDRAWAL DATE]. " +
      "After release the data cannot be withdrawn.",
  ),
  agree("data", "I understand how my data is processed and stored."),
  agree(
    "release",
    "I agree that my anonymized data is published under the CC BY 4.0 license. " +
      "Anyone may reuse it, including for commercial purposes.",
  ),
].join("");

export const screenCheck = `<p>Use a desktop or laptop computer with a keyboard.
Set the browser zoom to 100%. The study continues in full screen.</p>`;

export const screenTooSmall =
  "Your window is too small for this study. Please use a larger screen. No data was stored.";

export const instructions = `
<h2>Instructions</h2>
<ol>
<li>Look at the cross.</li>
<li>An image appears. Look at it as you like.</li>
<li>A grid of codes replaces the image for a moment. Read the code where you are looking.</li>
<li>Type that code. If you saw none, say so. Do not guess.</li>
</ol>
<p>Some images show only a face. Look at the face.</p>`;

export const practiceFailed =
  "The practice task was not completed, so the study ends here. No data was stored.";

export const partStart = (part) =>
  `<h2>Part ${part + 1} of ${CONFIG.parts}</h2><p>Each image stays for 1 to 7 seconds.
  You cannot predict when it ends. Take a break if you like.</p>`;

const select = (name, label, options) =>
  `<p><label>${label} <select name="${name}" required><option value="">choose</option>` +
  options.map((o) => `<option>${o}</option>`).join("") +
  `</select></label></p>`;

export const demographics = [
  select("age", "Age", ["18-24", "25-34", "35-44", "45-54", "55-64", "65 or older", "prefer not to say"]),
  select("gender", "Gender", ["woman", "man", "non-binary", "other", "prefer not to say"]),
  select("design", "Experience in interface or graphic design", [
    "none",
    "some",
    "professional",
    "prefer not to say",
  ]),
].join("");

export const debriefing = (pid) => `
<h2>Thank you</h2>
<p>The study measures where people look after 1 s, 3 s, and 7 s. The data trains models that
predict attention on user interfaces.</p>
<p>Your participant code is <strong>${pid}</strong>. Keep it if you may want your data deleted.</p>
<p>Contact: [CONTACT]. [COMPLETION INSTRUCTIONS]</p>`;
