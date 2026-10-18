// Rasterise public/icons/icon.svg → 192/512 PNGs (run once: node scripts/icons.mjs).
import { chromium } from "@playwright/test";
import fs from "node:fs";

const svg = fs.readFileSync("public/icons/icon.svg", "utf8");
const browser = await chromium.launch();
for (const size of [192, 512]) {
  const page = await browser.newPage({ viewport: { width: size, height: size } });
  await page.setContent(`<style>*{margin:0}svg{width:${size}px;height:${size}px;display:block}</style>${svg}`);
  await page.screenshot({ path: `public/icons/icon-${size}.png`, omitBackground: true });
}
await browser.close();
