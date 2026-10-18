"use client";
import { useEffect, useMemo, useState } from "react";
import type { Fn } from "./calculus";

type ExprModule = typeof import("./expr");
let cached: ExprModule | null = null;

/**
 * f(x) from an expression string. mathjs (~180 kB gz) is imported on demand so visuals that
 * don't parse expressions never download it; returns `fallback` until it arrives.
 */
export function useExprFn(expr: string, scope: Record<string, number> = {}, fallback: Fn | null = null): Fn | null {
  const [mod, setMod] = useState<ExprModule | null>(cached);
  useEffect(() => {
    if (!mod) import("./expr").then((m) => setMod((cached = m)));
  }, [mod]);
  const key = JSON.stringify(scope);
  // eslint-disable-next-line react-hooks/exhaustive-deps
  return useMemo(() => (mod ? mod.toFn(expr, scope) : fallback), [mod, expr, key]);
}

export function useExprModule() {
  const [mod, setMod] = useState<ExprModule | null>(cached);
  useEffect(() => {
    if (!mod) import("./expr").then((m) => setMod((cached = m)));
  }, [mod]);
  return mod;
}
