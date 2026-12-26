// Counterbalanced assignment of images to durations. Pure functions.
import seedrandom from "seedrandom";
import { CONFIG } from "./config.js";

export function shuffle(items, rng) {
  const out = [...items];
  for (let i = out.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [out[i], out[j]] = [out[j], out[i]];
  }
  return out;
}

/**
 * Trials of one session as `parts` lists of {image, duration}.
 *
 * List `list` takes one set of `imagesPerSession` images and one rotation of durations.
 * Over lists 0 .. 3 * sets - 1, every image occurs once at every duration. Each part has
 * the same number of images per duration in random order, so participants cannot predict
 * when an image ends. The participant seed only changes the order.
 */
export function sessionParts(images, list, seed) {
  const { durations, imagesPerSession, parts } = CONFIG;
  const k = durations.length;
  const sets = Math.floor(images.length / imagesPerSession);
  if (sets < 1) throw new Error(`Need at least ${imagesPerSession} images.`);
  const set = Math.floor(list / k) % sets;
  const chosen = images.slice(set * imagesPerSession, (set + 1) * imagesPerSession);
  const rng = seedrandom(seed);
  const size = imagesPerSession / k / parts;
  const byDuration = durations.map((duration, d) =>
    shuffle(
      chosen.filter((_, i) => (i + list) % k === d),
      rng,
    ).map((image) => ({ image, duration })),
  );
  return Array.from({ length: parts }, (_, p) =>
    shuffle(
      byDuration.flatMap((trials) => trials.slice(p * size, (p + 1) * size)),
      rng,
    ),
  );
}
