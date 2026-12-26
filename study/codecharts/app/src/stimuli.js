// Stimuli: licensed image files from a manifest, or placeholder shapes drawn by the app.
import seedrandom from "seedrandom";
import { CONFIG } from "./config.js";

const SIZES = { webpage: [1000, 700], desktop: [1000, 700], mobile: [340, 700], poster: [500, 700] };

const svgUri = (width, height, body) =>
  "data:image/svg+xml," +
  encodeURIComponent(
    `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}">` +
      `<rect width="100%" height="100%" fill="#f4f4f4"/>${body}</svg>`,
  );

export function placeholders(count) {
  const categories = Object.keys(SIZES);
  return Array.from({ length: count }, (_, i) => {
    const id = `placeholder-${String(i).padStart(3, "0")}`;
    const category = categories[i % categories.length];
    const [width, height] = SIZES[category];
    const rng = seedrandom(id);
    const shapes = Array.from({ length: 6 }, () => {
      const [w, h] = [40 + rng() * width * 0.3, 30 + rng() * height * 0.2];
      const [x, y] = [rng() * (width - w), rng() * (height - h)];
      const fill = `hsl(${Math.floor(rng() * 360)} 60% 50%)`;
      return `<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${fill}"/>`;
    }).join("");
    return { id, category, width, height, src: svgUri(width, height, shapes) };
  });
}

/**
 * Images of public/stimuli/manifest.json, a list of {id, category, width, height, src} with
 * interleaved categories. Without that file the app shows placeholders.
 */
export async function loadImages() {
  const response = await fetch("stimuli/manifest.json");
  return response.ok ? response.json() : placeholders(CONFIG.imagesPerSession);
}

/** Validation image: a simple face on a plain background at a seeded position. */
export function sentinel(seed) {
  const { width, height } = CONFIG.frame;
  const r = CONFIG.sentinelRadius;
  const rng = seedrandom(seed);
  const x = Math.round(2 * r + rng() * (width - 4 * r));
  const y = Math.round(2 * r + rng() * (height - 4 * r));
  const body =
    `<circle cx="${x}" cy="${y}" r="${r}" fill="#f2c14e" stroke="#222" stroke-width="3"/>` +
    `<circle cx="${x - 18}" cy="${y - 12}" r="7"/><circle cx="${x + 18}" cy="${y - 12}" r="7"/>` +
    `<path d="M${x - 22} ${y + 18}q22 20 44 0" fill="none" stroke="#222" stroke-width="5"/>`;
  return {
    id: `sentinel-${seed}`,
    category: "sentinel",
    width,
    height,
    src: svgUri(width, height, body),
    target: { x, y },
  };
}
