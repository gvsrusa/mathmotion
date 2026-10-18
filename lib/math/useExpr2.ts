"use client";
import { useEffect, useMemo, useState } from "react";
import type { Fn2 } from "./expr2";

type Mod = typeof import("./expr2");
let cached: Mod | null = null;

/**
 * Compile several two-variable expressions at once (mathjs loaded on demand).
 * Returns `undefined` while mathjs loads, otherwise one entry per expr (null = could not read).
 */
export function useExprFns2(exprs: string[], vars: [string, string] = ["x", "y"], scope: Record<string, number> = {}): (Fn2 | null)[] | undefined {
  const [mod, setMod] = useState<Mod | null>(cached);
  useEffect(() => {
    if (!mod) import("./expr2").then((m) => setMod((cached = m)));
  }, [mod]);
  const key = JSON.stringify([exprs, vars, scope]);
  // eslint-disable-next-line react-hooks/exhaustive-deps
  return useMemo(() => (mod ? exprs.map((e) => mod.toFn2(e, vars, scope)) : undefined), [mod, key]);
}
