# CodeCharts study

Materials for a multi-duration attention study on user interfaces: `protocol.md`, `information_sheet.md`, `consent.md`, `datasheet.md`, `stimuli/LICENSES.md`, `sample_size.md`.

```
cd app && npm ci
npm start          # http://127.0.0.1:5173, data in app/data/<participant>.json
npm test           # unit tests and the simulated session
npm run simulate   # simulated session only, writes app/data/simulated.json
cd .. && uv run --no-project sample_size.py PATH   # PATH is the UEyes_dataset directory
```

`?list=N` selects a counterbalancing list; without it the app picks one at random. The app shows placeholder shapes. For real stimuli, put the images and a `manifest.json` into `app/public/stimuli/`. The manifest is a list of `{id, category, width, height, src}` with interleaved categories. `src` is a path such as `stimuli/web-001.png`. The local server is not a hosting backend: a hosted study needs a server that stores sessions, balances lists, and does not log IP addresses. Before recruitment, fill the placeholders in `app/src/pages.js`.
