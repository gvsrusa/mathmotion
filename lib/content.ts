import "server-only";
import fs from "node:fs/promises";
import path from "node:path";
import { compileMDX } from "next-mdx-remote/rsc";
import { mdxComponents } from "@/components/lesson/mdx-components";
import type { Node } from "@/lib/curriculum";

export type Frontmatter = {
  id: string;
  title: string;
  level: string;
  topic: string;
  prerequisites: string[];
  next: string[];
  tags: string[];
  depth: string[];
  sources: string[];
  realWorld: string;
  summary?: string;
};

export const lessonFile = (n: Pick<Node, "level" | "topic" | "id">) =>
  path.join(process.cwd(), "content", n.level, n.topic, `${n.id}.mdx`);

export async function loadLesson(n: Node) {
  const source = await fs.readFile(lessonFile(n), "utf8");
  return compileMDX<Frontmatter>({
    source,
    components: mdxComponents,
    // Lesson MDX is our own trusted content: allow JS expressions in props (arrays, objects).
    options: { parseFrontmatter: true, blockJS: false, blockDangerousJS: true },
  });
}
