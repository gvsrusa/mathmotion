import { execFileSync } from "node:child_process";
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { expect, it } from "vitest";

it("versions offline content by bytes and includes all lesson navigation payloads on demand", () => {
  const cwd = mkdtempSync(join(tmpdir(), "mathmotion-sw-"));
  const lesson = join(cwd, "out/learn/example");
  const build = () => {
    execFileSync(process.execPath, [resolve("scripts/build-sw.mjs")], { cwd });
    const sw = readFileSync(join(cwd, "out/sw.js"), "utf8");
    const value = (key: string) => JSON.parse(sw.match(new RegExp(`^const ${key} = (.+);$`, "m"))![1]);
    return { cache: value("CACHE"), shell: value("PRECACHE"), lessons: value("LESSONS") };
  };
  try {
    mkdirSync(lesson, { recursive: true });
    writeFileSync(join(cwd, "out/index.html"), "home");
    writeFileSync(join(lesson, "index.html"), "abc");
    writeFileSync(join(lesson, "index.txt"), "payload");
    writeFileSync(join(lesson, "__next._tree.txt"), "tree");
    const initial = build();
    expect(initial.shell).toEqual(["/"]);
    expect(initial.lessons.sort()).toEqual(["/learn/example/", "/learn/example/__next._tree.txt", "/learn/example/index.txt"]);
    expect(build().cache).toBe(initial.cache);
    writeFileSync(join(lesson, "index.html"), "xyz");
    const revised = build();
    expect(revised.cache).not.toBe(initial.cache);
    writeFileSync(join(cwd, "out/index.html"), "edit");
    expect(build().cache).not.toBe(revised.cache);
  } finally {
    rmSync(cwd, { recursive: true, force: true });
  }
});
