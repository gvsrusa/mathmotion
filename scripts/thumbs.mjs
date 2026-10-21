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
const pick = new Map(); // lesson id → chosen block index
const SPARSE = 2300; // bytes; a 320px JPEG this small is mostly empty background
// THUMB_BEST=1: scan all of the first 8 blocks and keep the most detailed (for lessons whose Hook starts empty).
const BEST = process.env.THUMB_BEST === "1";
// THUMB_PLAY=1: press the block's first play/train/race/run button and let it work before the shot (visuals that start empty).
const PLAY = process.env.THUMB_PLAY === "1";

for (const theme of ["dark", "light"]) {
  // deviceScaleFactor 0.5 → a 640×360 CSS box lands as a 320×180 image.
  const ctx = await browser.newContext({ viewport: { width: 800, height: 900 }, deviceScaleFactor: 0.5 });
  // PLAY mode keeps motion on so autoplaying visuals actually draw before the shot.
  await ctx.addInitScript(([t, play]) => {
    localStorage.setItem("mm:theme", t);
    if (!play) localStorage.setItem("mm:motion", "reduce");
  }, [theme, PLAY]);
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
      // Dark pass picks the block, light pass reuses it so both themes show the same picture.
      // Keep the first readable drawing unless it is near-blank (tiny JPEG); then take the most detailed of the next few.
      let best = null;
      const chosen = pick.get(id);
      for (const [i, el] of blocks.slice(0, 8).entries()) {
        if (chosen !== undefined && i !== chosen) continue;
        await el.scrollIntoViewIfNeeded();
        await page.waitForTimeout(1200); // let it settle
        if (PLAY) {
          const go = el.getByRole("button", { name: /^\W*(play|train|race|run|pull|start|go|roll|sample|reveal|all trials)\b/i }).first();
          if (await go.count()) {
            await go.click().catch(() => {});
            await page.waitForTimeout(Number(process.env.THUMB_WAIT ?? 5000));
          }
        }
        // Crop to the block's most detailed readable drawing (largest JPEG), skipping its controls: the biggest
        // one is often an empty loss chart waiting for training. None readable → try the next block.
        let buf = null;
        for (const draw of await el.locator("svg, canvas").all()) {
          const box = await draw.boundingBox();
          if (!box || box.width < 240 || box.height < 120) continue;
          const b = await draw.screenshot({ type: "jpeg", quality: 72, animations: "disabled" });
          if (!buf || b.length > buf.length) buf = b;
        }
        if (!buf) continue;
        if (!best || buf.length > best.buf.length) best = { i, buf };
        if (chosen !== undefined || (!BEST && (best.buf.length >= SPARSE || i >= best.i + 3))) break;
      }
      if (best) {
        fs.writeFileSync(path.join(OUT, `${id}-${theme}.jpg`), best.buf);
        pick.set(id, best.i);
      }
      const shot = !!best;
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
