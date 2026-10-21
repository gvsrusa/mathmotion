import * as V from "@/components/visuals";
import { AskDot } from "./AskDot";
import { Exercise } from "./Exercise";
import { Depth, Dot, Hook, NameIt, Play, See, Try } from "./Steps";
import { MathText, tex } from "./MathText";

/**
 * Math without links. Use the `t` attribute so MDX leaves backslashes and braces alone:
 * <M t="\frac{1}{2}" />, <M display t="e^{i\pi} = -1" />.
 */
function M({ t, display = false }: { t: string; display?: boolean }) {
  const Tag = display ? "div" : "span";
  return <Tag className={display ? "my-3 overflow-x-auto text-xl" : ""} tabIndex={display ? 0 : undefined} dangerouslySetInnerHTML={{ __html: tex(t, display) }} />;
}

export const mdxComponents = {
  ...V,
  Hook,
  Play,
  See,
  NameIt,
  Try,
  Depth,
  Dot,
  Exercise,
  AskDot,
  MathText,
  M,
};
