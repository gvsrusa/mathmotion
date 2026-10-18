// Screenshot a page with its own headless Chromium (safe to run from parallel agents).
//   node scripts/shot.mjs <url> <out.png> [width=1280] [--full] [--wait=ms]
// Prints console errors / page errors so broken visuals are caught.
import { chromium } from "@playwright/test";

const [url, out, w = "1280"] = process.argv.slice(2).filter((a) => !a.startsWith("--"));
const full = process.argv.includes("--full");
const wait = Number(process.argv.find((a) => a.startsWith("--wait="))?.slice(7) ?? 1500);
const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: Number(w), height: 900 } });
const errors = [];
page.on("pageerror", (e) => errors.push("pageerror: " + e.message));
page.on("console", (m) => m.type() === "error" && errors.push("console: " + m.text()));
await page.goto(url, { waitUntil: "networkidle" });
// scroll through so lazy (on-view) visuals mount
await page.evaluate(async () => {
  for (let y = 0; y < document.body.scrollHeight; y += 600) {
    window.scrollTo(0, y);
    await new Promise((r) => setTimeout(r, 120));
  }
  window.scrollTo(0, 0);
});
await page.waitForTimeout(wait);
await page.screenshot({ path: out, fullPage: full });
const broken = await page.locator(".katex-error").count();
console.log(JSON.stringify({ out, errors, katexErrors: broken }));
await browser.close();
