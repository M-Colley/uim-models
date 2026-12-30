import { mkdir, writeFile } from "node:fs/promises";
import { defineConfig } from "vite";

// Local data sink: POST /save/<id> writes data/<id>.json. The dev server listens on
// localhost only. A hosted study needs its own backend.
const saveData = () => ({
  name: "save-data",
  configureServer(server) {
    server.middlewares.use("/save", async (req, res) => {
      const id = req.url.slice(1);
      if (req.method !== "POST" || !/^[0-9a-f]{8}$/.test(id)) {
        res.statusCode = 400;
        return res.end();
      }
      const chunks = [];
      for await (const chunk of req) chunks.push(chunk);
      const dir = new URL("./data/", import.meta.url);
      await mkdir(dir, { recursive: true });
      await writeFile(new URL(`${id}.json`, dir), Buffer.concat(chunks), { flag: "wx" });
      res.end("ok");
    });
  },
});

// "mpa" answers 404 for a missing stimulus manifest instead of index.html.
export default defineConfig({
  appType: "mpa",
  plugins: [saveData()],
  server: { host: "127.0.0.1" },
});
