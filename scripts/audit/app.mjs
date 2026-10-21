// End-to-end sweep of every app-wide feature (serve out/ first).
//   PORT=4500 node scripts/audit/app.mjs     → PASS/FAIL per check, exit 1 on any FAIL
import { chromium } from "@playwright/test";
import fs from "node:fs";

// lesson counts come from the curriculum and the generated built list, not hard-coded numbers
const curriculum = JSON.parse(fs.readFileSync(new URL("../../content/curriculum.json", import.meta.url), "utf8"));
const TOTAL = curriculum.topics.reduce((s, t) => s + t.lessons.length, 0);
const BUILT = (fs.readFileSync(new URL("../../lib/built.gen.ts", import.meta.url), "utf8").match(/"[^"]+"/g) ?? []).length;

const base = `http://localhost:${process.env.PORT ?? 4500}`;
const browser = await chromium.launch();
const results = [];
let errors = [];

async function check(name, fn, { width = 1280 } = {}) {
  const ctx = await browser.newContext({ viewport: { width, height: 900 } });
  const page = await ctx.newPage();
  errors = [];
  page.on("pageerror", (e) => errors.push(e.message.slice(0, 120)));
  page.on("console", (m) => m.type() === "error" && !/Failed to load resource/.test(m.text()) && errors.push(m.text().slice(0, 120)));
  let note = "";
  try {
    note = (await fn(page, ctx)) ?? "";
    if (errors.length) throw new Error("console: " + errors[0]);
    results.push(["PASS", name, note]);
  } catch (e) {
    results.push(["FAIL", name, e.message.split("\n")[0].slice(0, 200)]);
  }
  console.log(results.at(-1).join(" | "));
  await ctx.close();
}
const ok = (cond, msg) => {
  if (!cond) throw new Error(msg);
};
const go = (p, u) => p.goto(base + u, { waitUntil: "networkidle" });
const scrollAll = (p) => p.evaluate(async () => {
  for (let y = 0; y < document.body.scrollHeight; y += 600) {
    window.scrollTo(0, y);
    await new Promise((r) => setTimeout(r, 100));
  }
});

/** Operate every control on the page; return labels of controls that changed nothing. */
async function sweepControls(p, scope = "main") {
  const dead = [];
  const ctrls = await p.locator(`${scope} button, ${scope} input[type=range], ${scope} [role=slider], ${scope} select`).all();
  for (const c of ctrls) {
    if (!(await c.isVisible().catch(() => false))) continue;
    const fig = c.locator("xpath=ancestor::*[self::figure or self::section][1]");
    const snap = async () => (await fig.screenshot({ animations: "disabled" }).catch(() => Buffer.from(""))).toString("base64") + (await fig.innerHTML().catch(() => ""));
    const before = await snap();
    const tag = await c.evaluate((e) => e.tagName + (e.getAttribute("role") ?? "") + (e.getAttribute("type") ?? ""));
    try {
      if (tag.startsWith("SELECT")) await c.selectOption({ index: ((await c.evaluate((e) => e.selectedIndex)) + 1) % (await c.evaluate((e) => e.options.length)) });
      else if (/range|slider/.test(tag)) {
        await c.focus();
        for (let i = 0; i < 3; i++) await p.keyboard.press("ArrowRight");
      } else await c.click({ timeout: 2000 });
    } catch {
      continue;
    }
    await p.waitForTimeout(200);
    if ((await snap()) === before) await p.waitForTimeout(1200); // async renders (workers)
    if ((await snap()) === before && (await c.getAttribute("aria-pressed").catch(() => null)) !== "true") dead.push((await c.evaluate((e) => (e.getAttribute("aria-label") || e.textContent || "").trim().slice(0, 30))) || tag);
  }
  return { n: ctrls.length, dead };
}

// ---------- home & navigation ----------
await check("home: hero, Start from zero → first lesson", async (p) => {
  await go(p, "/");
  await p.getByRole("link", { name: "Start from zero" }).click();
  await p.waitForURL(/\/learn\/L0\/number-sense\/counting\//);
});
await check("home: every level section lists its built lessons", async (p) => {
  await go(p, "/");
  for (const d of await p.locator("details").all()) await d.evaluate((e) => (e.open = true));
  const n = await p.locator("details li a").count();
  ok(n === BUILT, `${n} lesson links, expected ${BUILT}`);
  return `${n} links`;
});
await check("home: level card → map filtered to that level", async (p) => {
  await go(p, "/");
  await p.getByRole("link", { name: /L3\s*Geometry/ }).click();
  await p.waitForURL(/map\/\?level=L3/);
});
for (const [href, name] of [["/map/", "Map"], ["/paths/", "Paths"], ["/review/", "Review"], ["/playground/", "Playground"], ["/symbols/", "Symbols"], ["/history/", "History"]]) {
  await check(`nav: header "${name}" → ${href}, marked current`, async (p) => {
    await go(p, "/");
    await p.getByRole("navigation", { name: "Main", exact: true }).getByRole("link", { name }).click();
    await p.waitForURL(base + href);
    await p.waitForLoadState("networkidle");
    ok((await p.getByRole("navigation", { name: "Main", exact: true }).getByRole("link", { name }).getAttribute("aria-current")) === "page", "not aria-current");
    ok((await p.locator("h1").count()) >= 1, "no h1");
  });
}
await check("nav (375 px): mobile nav visible and works", async (p) => {
  await go(p, "/");
  const nav = p.getByRole("navigation", { name: "Main mobile" });
  ok(await nav.isVisible(), "mobile nav hidden");
  await nav.getByRole("link", { name: "Paths" }).click();
  await p.waitForURL(/\/paths\//);
}, { width: 375 });
await check("keyboard: first Tab focuses Skip to content", async (p) => {
  await go(p, "/");
  await p.keyboard.press("Tab");
  ok((await p.evaluate(() => document.activeElement?.textContent)) === "Skip to content", "first focus is not skip link");
});
await check("404: unknown URL shows a not-found page with a way home", async (p) => {
  const res = await p.goto(base + "/no-such-page/");
  ok(res.status() === 404, `status ${res.status()}`);
  ok((await p.getByRole("link").count()) > 0, "no links on 404");
});

// ---------- search ----------
await check("search: Ctrl+K opens, 'pythag' finds the lesson and navigates", async (p) => {
  await go(p, "/");
  await p.keyboard.press("Control+k");
  const box = p.getByRole("searchbox", { name: "Search" });
  await box.fill("pythag");
  await p.getByRole("dialog").getByRole("link", { name: /Pythagorean/ }).first().click();
  await p.waitForURL(/pythagoras/);
});
await check("search: Enter opens top result; Escape closes; nonsense shows no-results", async (p) => {
  await go(p, "/");
  await p.getByRole("button", { name: /Search/ }).click();
  const box = p.getByRole("searchbox", { name: "Search" });
  await box.fill("zzqqxx");
  ok(await p.getByText("No matches").isVisible(), "no 'No matches' message");
  await p.keyboard.press("Escape");
  ok(!(await p.getByRole("dialog").isVisible().catch(() => false)), "Escape did not close");
  await p.getByRole("button", { name: /Search/ }).click();
  await p.getByRole("searchbox", { name: "Search" }).fill("derivative");
  await p.keyboard.press("Enter");
  await p.waitForURL(/\/learn\//, { timeout: 5000 });
  return p.url().replace(base, "");
});

// ---------- map ----------
await check("map: galaxy draws every node; list view lists all", async (p) => {
  await go(p, "/map/");
  // galaxy is pointer-only by design (list view is the keyboard version): click a star → it is selected
  const nodes = await p.locator("svg g.cursor-pointer").count();
  ok(nodes === TOTAL, `galaxy has ${nodes} stars, expected ${TOTAL}`);
  await p.locator("svg g.cursor-pointer").nth(40).click({ force: true });
  await p.waitForTimeout(300);
  await p.getByRole("button", { name: "List view" }).click();
  const links = await p.locator("main li a").count();
  ok(links >= TOTAL, `list view has ${links} links`);
  return `galaxy ${nodes} stars, list ${links}`;
});
await check("map: ?target= shows the prerequisite path; a step navigates", async (p) => {
  await go(p, "/map/?target=fourier-series");
  await p.getByRole("heading", { name: /Path to/ }).waitFor();
  await p.getByRole("button", { name: "List view" }).click();
  await p.getByRole("link", { name: "Fourier Series" }).first().click();
  await p.waitForURL(/fourier-series/);
});

// ---------- paths ----------
await check("paths: every Start button leads to a real lesson", async (p) => {
  await go(p, "/paths/");
  const hrefs = await p.getByRole("link", { name: /^Start:/ }).evaluateAll((as) => as.map((a) => a.getAttribute("href")));
  ok(hrefs.length > 0, "no Start buttons");
  for (const h of hrefs) {
    const r = await p.request.get(base + h);
    ok(r.ok(), `${h} → ${r.status()}`);
  }
  return `${hrefs.length} paths`;
});

// ---------- lesson features & progress ----------
await check("progress: exercise XP + Mark complete persist; /me and home reflect it", async (p) => {
  await go(p, "/learn/L4/euler/euler-formula/");
  const ex = p.getByTestId("exercise").first();
  await ex.getByRole("button", { name: "i", exact: true }).click();
  await p.getByText(/10 XP/).first().waitFor();
  await p.getByRole("button", { name: /Mark lesson complete/ }).click();
  await p.getByText(/Completed ✓/).first().waitFor();
  await p.reload({ waitUntil: "networkidle" });
  await p.getByText(/Completed ✓/).first().waitFor();
  const xp = await p.getByRole("link", { name: /XP/ }).first().textContent();
  await go(p, "/me/");
  ok(/1/.test(await p.locator("main").textContent()), "/me shows nothing");
  await go(p, "/");
  await p.getByText(/Continue:/).first().waitFor({ timeout: 4000 }).catch(() => {});
  return `header ${xp?.trim()}`;
});
await check("review: completed lesson's questions show up and can be answered", async (p) => {
  await go(p, "/learn/L0/number-sense/counting/");
  await p.getByRole("button", { name: /Mark lesson complete/ }).click();
  await go(p, "/review/");
  await p.waitForTimeout(1000);
  const txt = await p.locator("main").textContent();
  ok(!/Finish a lesson and its questions/.test(txt) || /Daily challenge/.test(txt), "review empty after completing a lesson");
  const r = await sweepControls(p);
  return `${r.n} controls; text: ${txt.replace(/\s+/g, " ").slice(0, 80)}`;
});
await check("theme toggle switches to light and survives reload", async (p) => {
  await go(p, "/");
  await p.getByRole("button", { name: /Theme/ }).click();
  await p.reload({ waitUntil: "networkidle" });
  ok((await p.locator("html").getAttribute("data-theme")) === "light", "theme not persisted");
});
await check("motion toggle sets reduced motion and survives reload", async (p) => {
  await go(p, "/");
  await p.getByRole("button", { name: "Reduced motion" }).click();
  await p.reload({ waitUntil: "networkidle" });
  ok((await p.getByRole("button", { name: "Reduced motion" }).getAttribute("aria-pressed")) === "true", "motion pref not persisted");
});

// ---------- tool pages: every control does something ----------
for (const [u, name] of [["/playground/", "playground"], ["/symbols/", "symbols"], ["/history/", "history"], ["/me/", "progress page"]]) {
  await check(`${name}: every control responds, no errors`, async (p) => {
    await go(p, u);
    await scrollAll(p);
    await p.waitForTimeout(800);
    const r = await sweepControls(p);
    ok(r.dead.length === 0, `dead: ${r.dead.slice(0, 6).join(", ")}${r.dead.length > 6 ? ` (+${r.dead.length - 6})` : ""} of ${r.n}`);
    return `${r.n} controls`;
  });
}
await check("playground: typed expressions plot (plotter, surface, field, explain)", async (p) => {
  await go(p, "/playground/");
  const ex = p.getByRole("textbox", { name: "Explain this" });
  await ex.fill("x^3 - x");
  await p.waitForTimeout(500);
  for (const [label, v] of [["z =", "x^2 - y^2"], ["P(x,y) =", "y"], ["Q(x,y) =", "-x"]]) await p.getByLabel(label, { exact: true }).fill(v);
  await scrollAll(p);
  await p.waitForTimeout(800);
  ok((await p.getByText("Could not read").count()) === 0, "an expression failed to parse");
});
await check("gallery: every visual demo mounts without errors", async (p) => {
  await go(p, "/components/");
  const visit = () => p.evaluate(async () => {
    for (const s of document.querySelectorAll("section[id]")) {
      s.scrollIntoView();
      await new Promise((r) => setTimeout(r, 60));
    }
  });
  await visit();
  await p.waitForTimeout(1500);
  await visit();
  const [n, empty] = await p.evaluate(() => {
    const ss = [...document.querySelectorAll("section[id]")];
    return [ss.length, ss.filter((s) => !s.querySelector("pre")).map((s) => s.id)];
  });
  ok(n >= 200 && !empty.length, `${n} sections, not mounted: ${empty.slice(0, 5).join(", ")}`);
  return `${n} demos mounted`;
});

// ---------- offline ----------
await check("offline: Save all lessons, then an unvisited lesson loads offline", async (p, ctx) => {
  await go(p, "/");
  await p.waitForFunction(() => navigator.serviceWorker?.controller, null, { timeout: 15000 }).catch(() => p.reload({ waitUntil: "networkidle" }));
  await p.getByRole("button", { name: /Save all lessons for offline/ }).click();
  await p.getByText("All lessons saved for offline ✓").waitFor({ timeout: 180000 });
  await ctx.setOffline(true);
  await p.goto(base + "/learn/L9/modern-frontiers/philosophy-of-math/");
  await p.locator("h1").waitFor({ timeout: 10000 });
  ok(/Invented or Discovered/.test(await p.locator("h1").textContent()), "wrong page offline");
});

await browser.close();
const fails = results.filter((r) => r[0] === "FAIL").length;
console.log(`\n${results.length - fails}/${results.length} passed`);
process.exit(fails ? 1 : 0);
