// Validate lesson MDX without a full Next build:
//   node scripts/check-mdx.mjs [file ...]   (default: every content/**/*.mdx)
// Checks: MDX compiles, frontmatter matches curriculum.json, only known components used,
// all six steps present, ≥3 exercises/tasks, banned words absent.
import fs from "node:fs";
import path from "node:path";
import { compile } from "@mdx-js/mdx";
import { matter } from "vfile-matter";
import { VFile } from "vfile";

const root = path.resolve(import.meta.dirname, "..");
const cur = JSON.parse(fs.readFileSync(path.join(root, "content/curriculum.json"), "utf8"));
const lessons = new Map(cur.topics.flatMap((t) => t.lessons.map((l) => [l.id, { ...l, level: t.level, topic: t.id }])));
const KNOWN = new Set([
  "Hook", "Play", "See", "NameIt", "Try", "Depth", "Dot", "Exercise", "MathText", "M", "AskDot",
  ...JSON.parse(fs.readFileSync(path.join(root, "scripts/visuals.gen.json"), "utf8")),
]);

const walk = (d) => fs.readdirSync(d, { withFileTypes: true }).flatMap((e) => (e.isDirectory() ? walk(path.join(d, e.name)) : e.name.endsWith(".mdx") ? [path.join(d, e.name)] : []));
const files = process.argv.length > 2 ? process.argv.slice(2).map((f) => path.resolve(f)) : walk(path.join(root, "content"));

let failed = 0;
for (const file of files) {
  const errs = [];
  const src = fs.readFileSync(file, "utf8");
  const vf = new VFile({ value: src, path: file });
  matter(vf, { strip: true });
  const fm = vf.data.matter ?? {};
  try {
    await compile(vf);
  } catch (e) {
    errs.push(`MDX compile: ${e.message}`);
  }
  const l = lessons.get(fm.id);
  if (!l) errs.push(`unknown id ${fm.id}`);
  else {
    const rel = path.relative(path.join(root, "content"), file);
    if (rel !== `${l.level}/${l.topic}/${l.id}.mdx`) errs.push(`path should be content/${l.level}/${l.topic}/${l.id}.mdx`);
    if (fm.level !== l.level || fm.topic !== l.topic) errs.push("level/topic mismatch");
    if (JSON.stringify([...(fm.prerequisites ?? [])].sort()) !== JSON.stringify([...l.pre].sort()))
      errs.push(`prerequisites must equal curriculum: [${l.pre.join(", ")}]`);
  }
  for (const k of ["title", "realWorld", "sources", "next", "tags", "depth"]) if (!fm[k] || fm[k] === "TODO") errs.push(`frontmatter ${k} missing`);
  for (const n of fm.next ?? []) if (!lessons.has(n)) errs.push(`next: unknown id ${n}`);
  if (!(fm.sources ?? []).length) errs.push("cite at least one source");
  const used = new Set([...src.matchAll(/<([A-Z]\w*)/g)].map((m) => m[1]));
  for (const c of used) if (!KNOWN.has(c)) errs.push(`unknown component <${c}>`);
  const VIS = new Set(JSON.parse(fs.readFileSync(path.join(root, "scripts/visuals.gen.json"), "utf8")));
  if (![...used].some((c) => VIS.has(c) && !["LinkedFormula", "Mascot", "FormulaMorph"].includes(c))) errs.push("needs at least one interactive visual");
  for (const s of ["Hook", "Play", "See", "NameIt", "Try"]) if (!src.includes(`<${s}>`)) errs.push(`missing <${s}>`);
  const tasks = (src.match(/<Exercise\b/g) ?? []).length + (src.match(/task=\{\{/g) ?? []).length + (src.match(/<DotGroups[^>]*\bflash\b/g) ?? []).length;
  if (tasks < 3) errs.push(`needs ≥3 exercises/tasks (found ${tasks})`);
  // inside JS expressions ({{ prompt: "…" }}) strings are JS: "\circ" silently becomes "circ"
  for (const [, k, v] of src.matchAll(/\b(prompt|hint|explain|label|title|say|caption)\s*:\s*"((?:[^"\\\n]|\\.)*)"/g))
    if (/(^|[^\\])\\[a-zA-Z]/.test(v)) errs.push(`single backslash in JS string ${k}: "${v.slice(0, 40)}" (write \\\\)`);
  if (/\b(obviously|trivially|clearly)\b/i.test(src)) errs.push('banned word ("obviously"/"trivially"/"clearly")');
  if (errs.length) {
    failed++;
    console.log(`✗ ${path.relative(root, file)}\n  - ${errs.join("\n  - ")}`);
  } else console.log(`✓ ${path.relative(root, file)}`);
}
process.exit(failed ? 1 : 0);
