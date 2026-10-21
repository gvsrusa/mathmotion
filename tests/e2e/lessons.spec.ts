import { expect, test } from "@playwright/test";
import AxeBuilder from "@axe-core/playwright";
import { nodes, lessonHref } from "../../lib/curriculum";

// ONLY=id1,id2 limits the run to some lessons (handy in a worktree).
const only = process.env.ONLY?.split(",");
const built = nodes.filter((n) => n.built && (!only || only.includes(n.id)));

for (const n of built) {
  test(`lesson renders: ${n.id}`, async ({ page }) => {
    const errors: string[] = [];
    page.on("pageerror", (e) => errors.push(e.message));
    page.on("console", (m) => m.type() === "error" && errors.push(m.text()));
    await page.goto(lessonHref(n));
    await expect(page.locator("h1")).toBeVisible();
    for (const id of ["hook", "play", "see", "name", "try", "connect"]) await expect(page.locator(`section#${id}`)).toHaveCount(1);
    // every lesson has at least one live visual and 3+ exercises/tasks
    await expect(page.locator("main figure").first()).toBeVisible();
    await page.locator("section#try").scrollIntoViewIfNeeded();
    await page.waitForTimeout(500);
    expect(await page.locator('[data-testid="exercise"], [data-testid="task"]').count()).toBeGreaterThanOrEqual(3);
    // no broken math anywhere: KaTeX parse errors or unreadable plot expressions
    await page.getByRole("radio", { name: "Rigorous" }).click();
    await page.waitForTimeout(300);
    await expect(page.locator(".katex-error")).toHaveCount(0);
    await expect(page.getByText("Could not read")).toHaveCount(0);
    expect(errors).toEqual([]);
    // every lesson passes axe (with lazy visuals mounted)
    for (let y = 0; y < 30000; y += 700) await page.evaluate((v) => window.scrollTo(0, v), y);
    await page.waitForTimeout(800);
    const res = await new AxeBuilder({ page }).analyze();
    expect(res.violations.map((v) => `${v.id}: ${v.nodes.slice(0, 2).map((n) => n.target.join(" ")).join(" | ")}`)).toEqual([]);
  });
}

test("unit circle responds to keyboard within a frame", async ({ page }) => {
  await page.goto("/learn/L3/trigonometry/radians-unit-circle/");
  const handle = page.getByRole("slider", { name: "Angle θ" }).first();
  await handle.focus();
  const before = Number(await handle.getAttribute("aria-valuenow"));
  const t0 = Date.now();
  await page.keyboard.press("ArrowRight");
  await expect(handle).toHaveAttribute("aria-valuenow", String(before + 15));
  expect(Date.now() - t0).toBeLessThan(500);
});

test("number line drag + keys move the value", async ({ page }) => {
  await page.goto("/learn/L0/negatives/negative-numbers/");
  await page.waitForLoadState("networkidle"); // key handlers attach on hydration
  const slider = page.locator('g[role="slider"]').first();
  await slider.focus();
  const v = Number(await slider.getAttribute("aria-valuenow"));
  await page.keyboard.press("ArrowLeft");
  await expect(slider).toHaveAttribute("aria-valuenow", String(v - 1));
});

test("exercise gives instant feedback and XP", async ({ page }) => {
  await page.goto("/learn/L4/euler/euler-formula/");
  const ex = page.getByTestId("exercise").first();
  await ex.getByRole("button", { name: "i", exact: true }).click();
  await expect(ex).toContainText("Correct!");
  await expect(page.getByText(/10 XP/).first()).toBeVisible();
});

test("depth toggle reveals rigorous content", async ({ page }) => {
  await page.goto("/learn/L4/euler/euler-formula/");
  await expect(page.getByText("Definition used.")).toHaveCount(0);
  await page.getByRole("radio", { name: "Rigorous" }).click();
  await expect(page.getByText("Definition used.")).toBeVisible();
});

test("linked formula chip highlights the visual", async ({ page }) => {
  await page.goto("/learn/L4/euler/euler-formula/");
  await page.waitForLoadState("networkidle");
  const chip = page.getByRole("button", { name: /cos θ — horizontal/ });
  await chip.click();
  await expect(chip).toHaveAttribute("aria-pressed", "true");
  await expect(page.locator('[data-link-el="cos"]').first()).toHaveAttribute("stroke-width", "6");
});

test("reduced motion shows static key frames", async ({ page }) => {
  await page.emulateMedia({ reducedMotion: "reduce" });
  await page.goto("/learn/L4/euler/euler-formula/");
  await expect(page.locator("main figure ol li").first()).toBeVisible();
});

test("stub lessons render with a path link", async ({ page }) => {
  // any lesson not yet written (picked dynamically so building lessons never breaks this test)
  const stub = nodes.find((n) => !n.built);
  test.skip(!stub, "every lesson is built");
  await page.goto(lessonHref(stub!));
  await expect(page.getByText(/arrives in Phase \d/)).toBeVisible();
});
