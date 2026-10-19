// Screenshots each lesson's first Hook visual into public/thumbs/<id>-{dark,light}.jpg for lesson cards.
// Run after `npm run build`: `node scripts/thumbs.mjs [lessonId…]`. Commit the output; build does not regenerate it.
import fs from "node:fs";
import path from "node:path";
import { spawn } from "node:child_process";
import { chromium } from "@playwright/test";

const PORT = 4199;
const OUT = "public/thumbs";
const only = new Set(process.argv.slice(2));
const lessons = fs
  .globSync("out/learn/*/*/*/index.html")
  .map((f) => ({ url: "/" + path.dirname(path.relative("out", f)) + "/", id: path.basename(path.dirname(f)) }))
  .filter((l) => !only.size || only.has(l.id));

fs.mkdirSync(OUT, { recursive: true });
const server = spawn("npx", ["serve", "out", "-l", String(PORT)], { stdio: "ignore" });
await new Promise((r) => setTimeout(r, 2500));
const browser = await chromium.launch();
const failed = [];

for (const theme of ["dark", "light"]) {
  // deviceScaleFactor 0.5 → a 640×360 CSS box lands as a 320×180 image.
  const ctx = await browser.newContext({ viewport: { width: 800, height: 900 }, deviceScaleFactor: 0.5 });
  await ctx.addInitScript((t) => {
    localStorage.setItem("mm:theme", t);
    localStorage.setItem("mm:motion", "reduce");
  }, theme);
  const page = await ctx.newPage();
  for (const { url, id } of lessons) {
    try {
      await page.goto(`http://localhost:${PORT}${url}`, { waitUntil: "networkidle" });
      // First direct child of the Hook prose that draws something and is not the mascot row.
      const el = page.locator("#hook .prose-mm > *").filter({ has: page.locator("svg, canvas") }).filter({ hasNot: page.locator("p.rounded-xl") }).first();
      await el.scrollIntoViewIfNeeded();
      await page.waitForTimeout(1200); // lazy visuals mount on view, then settle
      // Hide floating UI (mascot, header), then crop to the visual's largest drawing, skipping its controls.
      await page.addStyleTag({ content: "header, body > div[class*='fixed'], [class*='fixed'] { visibility: hidden !important }" });
      const big = await el.locator("svg, canvas").evaluateAll((ns) => {
        const a = ns.map((n) => n.getBoundingClientRect()).map((r) => r.width * r.height);
        return a.indexOf(Math.max(...a));
      });
      const draw = el.locator("svg, canvas").nth(big);
      const box = await draw.boundingBox();
      await (box && box.width > 160 && box.height > 90 ? draw : el).screenshot({ path: path.join(OUT, `${id}-${theme}.jpg`), type: "jpeg", quality: 72, animations: "disabled" });
    } catch (e) {
      failed.push(`${id}-${theme}: ${e.message.split("\n")[0]}`);
    }
  }
  await ctx.close();
}

await browser.close();
server.kill();
console.log(`thumbs: ${lessons.length * 2 - failed.length} written, ${failed.length} failed`);
failed.forEach((f) => console.log("  ✗", f));
