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
 * List `list` takes one set of `imagesPerSession` images and one shift of the rotation.
 * Over `rotation.length` lists, every image takes every place in the rotation once. Each
 * part has the same mix of durations in random order, so participants cannot predict when
 * an image ends. The participant seed only changes the order.
 */
export function sessionParts(images, list, seed) {
  const { rotation, imagesPerSession, parts } = CONFIG;
  const k = rotation.length;
  const sets = Math.floor(images.length / imagesPerSession);
  if (sets < 1) throw new Error(`Need at least ${imagesPerSession} images.`);
  const set = Math.floor(list / k) % sets;
  const chosen = images.slice(set * imagesPerSession, (set + 1) * imagesPerSession);
  const rng = seedrandom(seed);
  const size = imagesPerSession / k / parts;
  // Images of one category take successive places, so each duration shows all categories.
  const sorted = [...chosen].sort((a, b) => a.category.localeCompare(b.category));
  const byPlace = rotation.map((duration, d) =>
    shuffle(
      sorted.filter((_, i) => (i + list) % k === d),
      rng,
    ).map((image) => ({ image, duration })),
  );
  return Array.from({ length: parts }, (_, p) =>
    shuffle(
      byPlace.flatMap((trials) => trials.slice(p * size, (p + 1) * size)),
      rng,
    ),
  );
}
