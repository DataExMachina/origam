// Draws the scenes with the real Excalidraw engine, in a headless browser.
//
//   npm ci
//   npx playwright install chromium    # or CHROME=chrome to use Google Chrome
//   node render.mjs                    # writes out/*.excalidraw.svg
import { createServer } from "node:http";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { extname, join } from "node:path";
import { build } from "esbuild";
import { chromium } from "playwright";

const here = import.meta.dirname;
const files = { additive: "gam-additive", lam: "smoothing-lam", intervals: "intervals" };
const types = { ".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".woff2": "font/woff2", ".json": "application/json" };

await build({
  absWorkingDir: here,
  entryPoints: ["page.js"],
  outdir: "bundle",
  bundle: true,
  splitting: true,
  format: "esm",
  loader: { ".woff2": "file" },
  define: { "process.env.NODE_ENV": '"production"', "import.meta.env": "{}" },
  logLevel: "error",
});

const server = createServer(async (request, response) => {
  const path = decodeURIComponent(new URL(request.url, "http://localhost").pathname);
  try {
    const body = await readFile(join(here, path));
    response.writeHead(200, { "Content-Type": types[extname(path)] ?? "application/octet-stream" }).end(body);
  } catch {
    response.writeHead(404).end();
  }
}).listen(0, "127.0.0.1");
await new Promise((resolve) => server.once("listening", resolve));

const curves = JSON.parse(await readFile(join(here, "curves.json"), "utf8"));
const browser = await chromium.launch({ channel: process.env.CHROME, args: process.env.CHROME ? ["--no-sandbox"] : [] });
await mkdir(join(here, "out"), { recursive: true });
try {
  for (const [scene, file] of Object.entries(files)) {
    const page = await browser.newPage(); // a new page: the seeds start again
    await page.goto(`http://127.0.0.1:${server.address().port}/page.html`);
    await page.waitForFunction(() => window.draw);
    const result = await page.evaluate(([name, data]) => window.draw(name, data), [scene, curves]);
    if (result.elements !== result.reopened) throw new Error(`${file}: Excalidraw reads back ${result.reopened} of ${result.elements} elements`);
    await writeFile(join(here, "out", `${file}.excalidraw.svg`), result.file);
    console.log(`${file}.excalidraw.svg  ${result.elements} elements  ${Math.round(result.file.length / 1024)} kB`);
    await page.close();
  }
} finally {
  await browser.close();
  server.close();
}
