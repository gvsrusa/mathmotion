// Real-browser sweep of every built lesson (serve out/ first: npx serve out -l 4500).
//   PORT=4500 [ONLY=id1,id2] [JOBS=6] node scripts/audit/interact.mjs
// Per lesson, with the Rigorous depth on (so every block renders):
//  - every button / slider / select / checkbox / draggable point (arrow keys) in each visual is operated; a control whose
//    visual looks and reads identical afterwards (twice: once more after the others moved) is "dead"
//  - every <Exercise>: a wrong answer must NOT pass, the MDX's own answer key MUST pass
//  - tasks already solved on load are flagged; page/console errors are collected
// Writes docs/audit/automated.json.
import fs from "node:fs";
import path from "node:path";
import { createHash } from "node:crypto";
import { chromium } from "@playwright/test";

const root = path.resolve(import.meta.dirname, "../..");
const base = `http://localhost:${process.env.PORT ?? 4500}`;
const only = process.env.ONLY?.split(",");
const JOBS = Number(process.env.JOBS ?? 6);

const walk = (d) => fs.readdirSync(d, { withFileTypes: true }).flatMap((e) => (e.isDirectory() ? walk(path.join(d, e.name)) : e.name.endsWith(".mdx") ? [path.join(d, e.name)] : []));
const lessons = walk(path.join(root, "content"))
  .map((f) => ({ file: f, rel: path.relative(path.join(root, "content"), f).replace(/\.mdx$/, "") }))
  .filter((l) => !only || only.includes(path.basename(l.rel)));

/** Exercise answer keys in document order (the page renders them in the same order). */
function exercises(src) {
  return [...src.matchAll(/<Exercise\b([\s\S]*?)\/>/g)].map(([, a]) => {
    const kind = a.match(/kind="(\w+)"/)?.[1];
    const expr = a.match(/\banswer=\{([^}]*)\}/)?.[1];
    let answer;
    try {
      answer = Function("Math", `return (${expr})`)(Math);
    } catch {
      answer = undefined;
    }
    return { kind, answer, expr };
  });
}

const hash = (b) => createHash("sha1").update(b).digest("hex");

async function snapshot(fig) {
  // ponytail: element screenshot catches canvas/WebGL changes the DOM can't show; autoplaying
  // visuals always differ, so they can hide a dead control (never fake one)
  const [img, dom] = await Promise.all([fig.screenshot({ animations: "disabled", timeout: 5000 }).catch(() => Buffer.from("")), fig.evaluate((f) => f.innerHTML)]);
  return hash(img) + hash(dom);
}

async function operate(page, el) {
  const info = await el.evaluate((e) => ({ tag: e.tagName, type: e.getAttribute("type"), role: e.getAttribute("role"), handle: e.classList.contains("mafs-movable-point"), disabled: e.disabled || e.getAttribute("aria-disabled") === "true" }));
  if (info.disabled) return false;
  if (info.handle) {
    // draggable Mafs point: arrow keys must move it (catches snapping that rounds key steps away)
    await el.focus();
    for (const k of ["ArrowRight", "ArrowRight", "ArrowUp", "ArrowUp"]) await page.keyboard.press(k);
    return true;
  }
  if (info.tag === "SELECT") {
    const n = await el.evaluate((e) => e.options.length);
    if (n < 2) return false;
    const cur = await el.evaluate((e) => e.selectedIndex);
    await el.selectOption({ index: (cur + 1) % n });
  } else if (info.tag === "INPUT" && info.type === "range") {
    await el.focus();
    const atMax = await el.evaluate((e) => Number(e.value) >= Number(e.max));
    for (let i = 0; i < 3; i++) await page.keyboard.press(atMax ? "ArrowLeft" : "ArrowRight");
  } else if (info.role === "slider") {
    await el.focus();
    const atMax = await el.evaluate((e) => Number(e.getAttribute("aria-valuenow")) >= Number(e.getAttribute("aria-valuemax")));
    for (let i = 0; i < 3; i++) await page.keyboard.press(atMax ? "ArrowLeft" : "ArrowRight");
  } else {
    await el.click({ timeout: 3000 });
  }
  return true;
}

const label = (el) => el.evaluate((e) => (e.getAttribute("aria-label") || e.textContent || e.getAttribute("title") || e.tagName).trim().replace(/\s+/g, " ").slice(0, 40));

async function auditLesson(browser, l) {
  const r = { lesson: l.rel, errors: [], figures: 0, animated: 0, controls: 0, dead: [], exercises: 0, badKeys: [], acceptsWrong: [], preSolved: 0 };
  const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
  page.on("pageerror", (e) => r.errors.push("pageerror: " + e.message.slice(0, 160)));
  page.on("console", (m) => m.type() === "error" && r.errors.push("console: " + m.text().slice(0, 160)));
  try {
    await page.goto(`${base}/learn/${l.rel}/`, { waitUntil: "networkidle" });
    await page.getByRole("radio", { name: "Rigorous" }).click();
    for (let y = 0; y < 40000; y += 700) await page.evaluate((v) => window.scrollTo(0, v), y);
    await page.waitForTimeout(800);
    r.preSolved = await page.locator('[data-testid="task"][data-done="true"]').count();

    // visuals
    const figs = await page.locator("main figure").all();
    r.figures = figs.length;
    for (const [fi, fig] of figs.entries()) {
      const ctrls = (await fig.locator('button, input[type="range"], [role="slider"], select, input[type="checkbox"], .mafs-movable-point').all()).slice(0, 30);
      r.controls += ctrls.length;
      await fig.scrollIntoViewIfNeeded();
      const idle = await snapshot(fig);
      await page.waitForTimeout(250);
      if ((await snapshot(fig)) !== idle) r.animated++; // changes on its own: dead-control check is blind here
      const suspects = [];
      for (const c of ctrls) {
        if (!(await c.isVisible())) continue;
        await fig.scrollIntoViewIfNeeded();
        await c.focus().catch(() => {}); // the focus ring alone must not count as a change
        await page.waitForTimeout(100);
        const before = await snapshot(fig);
        if (!(await operate(page, c).catch(() => false))) continue;
        await page.waitForTimeout(250);
        if ((await snapshot(fig)) === before) suspects.push(c);
      }
      for (const c of suspects) {
        // second chance: "Reset"/"Clear" only act once something changed
        await c.focus().catch(() => {});
        await page.waitForTimeout(100);
        const before = await snapshot(fig);
        await operate(page, c).catch(() => {});
        await page.waitForTimeout(250);
        // an already-selected option (aria-pressed stays true) rightly does nothing when pressed again
        if ((await snapshot(fig)) === before && (await c.getAttribute("aria-pressed").catch(() => null)) !== "true") r.dead.push(`fig${fi + 1}: ${await label(c)}`);
      }
    }

    // exercises: wrong answer must fail, the key must pass
    const keys = exercises(fs.readFileSync(l.file, "utf8"));
    const exs = await page.getByTestId("exercise").all();
    r.exercises = exs.length;
    if (exs.length !== keys.length) r.badKeys.push(`page has ${exs.length} exercises, MDX has ${keys.length}`);
    for (const [i, ex] of exs.entries()) {
      const k = keys[i];
      if (!k || typeof k.answer !== "number" || !Number.isFinite(k.answer)) {
        r.badKeys.push(`#${i + 1}: unreadable answer {${k?.expr}}`);
        continue;
      }
      await ex.scrollIntoViewIfNeeded();
      const ok = () => ex.getByText(/Correct!/).count();
      if (k.kind === "number") {
        const input = ex.locator("input");
        await input.fill(String(k.answer + 1e6));
        await input.press("Enter");
        if (await ok()) r.acceptsWrong.push(`#${i + 1}`);
        await input.fill(String(k.answer));
        await input.press("Enter");
      } else {
        const btns = await ex.locator('[role="group"] button').all();
        if (k.answer >= btns.length) {
          r.badKeys.push(`#${i + 1}: answer index ${k.answer} but ${btns.length} choices`);
          continue;
        }
        await btns[(k.answer + 1) % btns.length].click();
        if (btns.length > 1 && (await ok())) r.acceptsWrong.push(`#${i + 1}`);
        await btns[k.answer].click();
      }
      if (!(await ok())) r.badKeys.push(`#${i + 1}: key ${k.expr} not accepted`);
    }
  } catch (e) {
    r.errors.push("audit: " + e.message.split("\n")[0].slice(0, 160));
  }
  await page.close();
  return r;
}

const browser = await chromium.launch();
const results = [];
let next = 0;
await Promise.all(
  Array.from({ length: JOBS }, async () => {
    while (next < lessons.length) {
      const l = lessons[next++];
      const r = await auditLesson(browser, l);
      results.push(r);
      const flags = r.errors.length + r.dead.length + r.badKeys.length + r.acceptsWrong.length + r.preSolved;
      console.log(`${flags ? "✗" : "✓"} ${r.lesson}  controls ${r.controls}  dead ${r.dead.length}  anim ${r.animated}/${r.figures}  ex ${r.exercises}  bad ${r.badKeys.length + r.acceptsWrong.length}  err ${r.errors.length}`);
    }
  }),
);
await browser.close();
results.sort((a, b) => a.lesson.localeCompare(b.lesson));
const outFile = path.join(root, "docs/audit", only ? "automated.partial.json" : "automated.json");
fs.writeFileSync(outFile, JSON.stringify(results, null, 1));
console.log(`wrote ${path.relative(root, outFile)}`);
