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
      // Lazy visuals mount on view: sweep the page once so every section has its drawings.
      for (let y = 0; y < (await page.evaluate(() => document.body.scrollHeight)); y += 700) {
        await page.evaluate((v) => scrollTo(0, v), y);
        await page.waitForTimeout(150);
      }
      // Hide floating UI (mascot, header) so it never lands in a shot.
      await page.addStyleTag({ content: "header, body > div[class*='fixed'], [class*='fixed'] { visibility: hidden !important }" });
      // Visual blocks in lesson order (Hook first), skipping the mascot's speech row.
      const blocks = await page.locator(".prose-mm > *").filter({ has: page.locator("svg, canvas") }).filter({ hasNot: page.locator("p.rounded-xl") }).all();
      let shot = false;
      for (const el of blocks.slice(0, 8)) {
        await el.scrollIntoViewIfNeeded();
        await page.waitForTimeout(1200); // let it settle
        // Crop to the block's largest drawing, skipping its controls; too small to read → try the next block.
        const big = await el.locator("svg, canvas").evaluateAll((ns) => {
          const a = ns.map((n) => n.getBoundingClientRect()).map((r) => r.width * r.height);
          return a.indexOf(Math.max(...a));
        });
        const draw = el.locator("svg, canvas").nth(big);
        const box = await draw.boundingBox();
        if (!box || box.width < 240 || box.height < 120) continue;
        await draw.screenshot({ path: path.join(OUT, `${id}-${theme}.jpg`), type: "jpeg", quality: 72, animations: "disabled" });
        shot = true;
        break;
      }
      // HTML-only visuals (proof trees, steppers) draw no svg/canvas: shoot the top of the first visual frame instead.
      if (!shot) {
        const fig = page.locator(".prose-mm figure").first();
        await fig.scrollIntoViewIfNeeded();
        await page.waitForTimeout(1200);
        const box = await fig.boundingBox();
        if (!box) throw new Error("no visual found");
        await page.screenshot({ path: path.join(OUT, `${id}-${theme}.jpg`), type: "jpeg", quality: 72, clip: { ...box, height: Math.min(box.height, 360) } });
      }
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
