import { expect, test } from "@playwright/test";
import AxeBuilder from "@axe-core/playwright";

const ROUTES = ["/", "/me/", "/review/", "/map/", "/paths/", "/playground/", "/symbols/", "/history/", "/components/", "/learn/L4/euler/euler-formula/", "/learn/L0/number-sense/counting/", "/learn/L9/quantum-computing/grover/",
  // one lesson per Phase-2 package
  "/learn/L0/place-value/place-value/", "/learn/L1/order-of-operations/order-of-operations/", "/learn/L2/polynomials/quadratics/",
  "/learn/L3/constructions/compass-straightedge/", "/learn/L3/vectors-geom/dot-cross-product/", "/learn/L4/integrals/ftc/",
  "/learn/L4/multivariable/gradient/", "/learn/L5/matrices/determinant/", "/learn/L6/probability/monty-hall/",
  // one lesson per Phase-3 package
  "/learn/L6/logic-proof/logic/", "/learn/L6/graph-theory/shortest-paths/", "/learn/L6/computation/turing-machines/",
  "/learn/L7/odes/phase-portraits/", "/learn/L7/fourier/fourier-series/", "/learn/L7/chaos/mandelbrot-julia/",
  "/learn/L8/complex-analysis/riemann-zeta/", "/learn/L8/topology/knot-theory/", "/learn/L8/differential-geometry/geodesics-connections/",
  "/learn/L8/algebraic-geometry/elliptic-curves/",
  // one lesson per Phase-4 package (p4-d: grover, above)
  "/learn/L9/relativity/special-relativity/", "/learn/L9/quantum-mechanics/schrodinger-equation/",
  "/learn/L9/quantum-mechanics/spin-bloch/", "/learn/L9/qft/path-integrals-feynman/",
  "/learn/L9/quantum-geometry/anyons-jones/", "/learn/L9/modern-frontiers/langlands/"];

for (const r of ROUTES) {
  test(`axe: ${r}`, async ({ page }) => {
    await page.goto(r);
    await page.waitForTimeout(1200);
    const res = await new AxeBuilder({ page }).analyze();
    const summary = res.violations.map((v) => `${v.id}: ${v.nodes.slice(0, 3).map((n) => n.target.join(" ")).join(" | ")}`);
    expect(summary).toEqual([]);
  });
}

test("no horizontal scroll at 375px", async ({ page }, info) => {
  test.skip(info.project.name !== "mobile");
  for (const r of ROUTES) {
    await page.goto(r);
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
    expect(overflow, r).toBeLessThanOrEqual(1);
  }
});

test("search: ∇ finds gradient, divergence, curl", async ({ page }) => {
  await page.goto("/");
  await page.waitForLoadState("networkidle");
  await page.getByRole("button", { name: /Search/ }).click();
  await page.getByRole("searchbox", { name: "Search" }).fill("∇");
  const dialog = page.getByRole("dialog");
  await expect(dialog.getByRole("link", { name: /The Gradient/ })).toBeVisible();
  await expect(dialog.getByRole("link", { name: /Divergence & Curl/ })).toBeVisible();
});

test("map: path to Euler lists steps; list view works", async ({ page }) => {
  await page.goto("/map/?target=euler-formula");
  await expect(page.getByRole("heading", { name: /Path to Euler/ })).toBeVisible();
  await page.getByRole("button", { name: "List view" }).click();
  await expect(page.getByRole("link", { name: "Grover's Search" })).toBeVisible();
});

test("explain this: plots a function and links a lesson", async ({ page }) => {
  await page.goto("/playground/");
  const box = page.getByRole("textbox", { name: "Explain this" });
  await box.fill("e^{i\\pi}");
  await expect(page.getByRole("link", { name: /Euler's Formula/ }).first()).toBeVisible();
});

test("theme toggle switches to light", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("button", { name: /Theme/ }).click();
  await expect(page.locator("html")).toHaveAttribute("data-theme", "light");
});

test("works offline after first load", async ({ page, context }) => {
  await page.goto("/");
  await page.evaluate(() => navigator.serviceWorker.ready);
  await page.waitForFunction(async () => (await caches.keys()).length > 0 && (await caches.open((await caches.keys())[0]).then((c) => c.keys())).length > 150, null, { timeout: 30000 });
  // a lesson visited once is available offline too
  await page.goto("/learn/L4/euler/euler-formula/");
  await page.waitForTimeout(1000);
  await context.setOffline(true);
  await page.goto("/map/");
  await expect(page.locator("h1")).toContainText("Knowledge Map");
  await page.goto("/learn/L4/euler/euler-formula/");
  await expect(page.locator("h1")).toContainText("Euler");
  await context.setOffline(false);
});

test("review: finished lessons feed the queue; progress page shows the badge", async ({ page }) => {
  await page.goto("/");
  await page.evaluate(() =>
    localStorage.setItem("mm:progress", JSON.stringify({ completed: ["counting"], xp: 50, days: [], last: "counting", review: {}, reviewed: 0 })),
  );
  await page.goto("/");
  await expect(page.getByRole("link", { name: /Continue: Counting/ })).toBeVisible();
  await page.goto("/review/");
  await expect(page.getByText(/Question 1 of \d+/)).toBeVisible();
  // first button of the session card = first choice, or "Check" on an empty answer — both grade it
  await page.getByTestId("exercise").nth(1).getByRole("button").first().click();
  await page.getByRole("button", { name: /Next|Finish/ }).click();
  const stored = await page.evaluate(() => JSON.parse(localStorage.getItem("mm:progress")!));
  expect(stored.reviewed).toBe(1);
  expect(Object.keys(stored.review)[0]).toMatch(/^counting#/);
  await page.goto("/me/");
  await expect(page.getByText(/First lesson/)).toBeVisible();
});
