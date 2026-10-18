// Every internal href/src in the static export must resolve to a file in out/.
//   node scripts/audit/links.mjs   (after npm run build)
import fs from "node:fs";
import path from "node:path";

const out = path.resolve(import.meta.dirname, "../../out");
const walk = (d) => fs.readdirSync(d, { withFileTypes: true }).flatMap((e) => (e.isDirectory() ? walk(path.join(d, e.name)) : [path.join(d, e.name)]));
const exists = (u) => {
  const p = path.join(out, decodeURIComponent(u.split(/[?#]/)[0]));
  return fs.existsSync(p) && (fs.statSync(p).isFile() || fs.existsSync(path.join(p, "index.html")));
};

const broken = new Map();
const pages = walk(out).filter((f) => f.endsWith(".html"));
for (const f of pages) {
  const html = fs.readFileSync(f, "utf8");
  for (const [, u] of html.matchAll(/(?:href|src)="(\/[^"]*)"/g)) {
    if (u.startsWith("//") || exists(u)) continue;
    const from = "/" + path.relative(out, f);
    broken.set(u, [...(broken.get(u) ?? []), from]);
  }
}
for (const [u, from] of broken) console.log(`✗ ${u}  ← ${from.slice(0, 3).join(", ")}${from.length > 3 ? ` (+${from.length - 3})` : ""}`);
console.log(`${pages.length} pages, ${broken.size} broken internal links`);
process.exit(broken.size ? 1 : 0);
