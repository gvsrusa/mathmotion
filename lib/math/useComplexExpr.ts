"use client";
import { useEffect, useMemo, useState } from "react";
import type { CFn } from "./complexfn";

type Mod = typeof import("./complexexpr");
let cached: Mod | null = null;

/**
 * f(z) from a complex expression string (mathjs parser loaded on demand).
 * Returns `undefined` while loading, `null` if the expression could not be read.
 */
export function useComplexFn(expr: string): CFn | null | undefined {
  const [mod, setMod] = useState<Mod | null>(cached);
  useEffect(() => {
    if (!mod) import("./complexexpr").then((m) => setMod((cached = m)));
  }, [mod]);
  return useMemo(() => (mod ? mod.toComplexFn(expr) : undefined), [mod, expr]);
}
