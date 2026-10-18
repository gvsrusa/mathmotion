// Flesch–Kincaid grade of each lesson's kid-facing prose: <Hook> + <Play>, minus <Depth> blocks,
// including Dot's speech bubbles. Math (<M/>) is dropped. Target: ≤ 7 (L0 ≤ 3).
//   node scripts/audit/readability.mjs [--md]   (--md prints a markdown table, worst first)
import fs from "node:fs";
import path from "node:path";

const root = path.resolve(import.meta.dirname, "../..");
const walk = (d) => fs.readdirSync(d, { withFileTypes: true }).flatMap((e) => (e.isDirectory() ? walk(path.join(d, e.name)) : e.name.endsWith(".mdx") ? [path.join(d, e.name)] : []));

// ponytail: vowel-group syllable heuristic, ±1 grade vs. dictionary counts; fine for ranking
const syllables = (w) => Math.max(1, (w.toLowerCase().replace(/e$/, "").match(/[aeiouy]+/g) ?? []).length);

export function kidText(src) {
  const parts = [...src.matchAll(/<(Hook|Play)>([\s\S]*?)<\/\1>/g)].map((m) => m[2]).join("\n");
  const says = [...parts.matchAll(/\bsay="([^"]*)"/g)].map((m) => m[1] + ".");
  return [
    parts
      .replace(/<Depth[\s\S]*?<\/Depth>/g, " ")
      .replace(/<M\b[^>]*\/>/g, " x ")
      .replace(/<[A-Z][\s\S]*?\/>/g, " ") // self-closing visuals (props hold code, not prose)
      .replace(/<\/?[A-Za-z][^>]*>/g, " ")
      .replace(/[*_`#>]/g, ""),
    ...says,
  ].join(" ");
}

export function grade(text) {
  const words = text.match(/[A-Za-z][A-Za-z'-]*/g) ?? [];
  const sentences = Math.max(1, (text.match(/[.!?]+(\s|$)/g) ?? []).length);
  if (words.length < 15) return { words: words.length, grade: NaN };
  const syl = words.reduce((s, w) => s + syllables(w), 0);
  return { words: words.length, grade: 0.39 * (words.length / sentences) + 11.8 * (syl / words.length) - 15.59 };
}

const rows = walk(path.join(root, "content")).map((f) => {
  const rel = path.relative(path.join(root, "content"), f);
  return { lesson: rel.replace(/\.mdx$/, ""), level: rel.slice(0, 2), ...grade(kidText(fs.readFileSync(f, "utf8"))) };
});
rows.sort((a, b) => (b.grade || 0) - (a.grade || 0));

if (process.argv.includes("--md")) {
  console.log("| Lesson | Words (Hook+Play) | FK grade |\n|---|---|---|");
  for (const r of rows) console.log(`| ${r.lesson} | ${r.words} | ${Number.isNaN(r.grade) ? "—" : r.grade.toFixed(1)} |`);
} else {
  const byLevel = Object.groupBy(rows, (r) => r.level);
  for (const [lv, rs] of Object.entries(byLevel).sort()) {
    const g = rs.filter((r) => !Number.isNaN(r.grade)).map((r) => r.grade);
    console.log(`${lv}: median ${g.sort((a, b) => a - b)[g.length >> 1].toFixed(1)}, worst ${Math.max(...g).toFixed(1)}, over 7: ${g.filter((x) => x > 7).length}/${rs.length}`);
  }
}
