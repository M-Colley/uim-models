// Fixed parameters of the study. protocol.md states the same values.
export const CONFIG = {
  version: "0.1.0",
  durations: [1000, 3000, 7000], // ms
  // Durations of one image over the lists. Longer durations need more points (sample_size.md).
  rotation: [1000, 3000, 3000, 7000, 7000, 7000],
  fixationMs: 750,
  chartMs: 400,
  sentinelMs: 1000,
  frame: { width: 1000, height: 700 }, // display window in logical pixels
  minScale: 0.8,
  cell: { width: 100, height: 70 }, // code chart, in logical pixels
  imagesPerSession: 90,
  parts: 3, // each part has the same mix of durations
  sentinelsPerPart: 3,
  sentinelRadius: 50,
  hitRadius: 100, // max distance from code centre to sentinel centre
  practiceMaxAttempts: 3,
};
