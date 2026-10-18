"use client";
import { createContext, useCallback, useContext, useMemo, useRef, useState } from "react";
import { addXp } from "@/lib/progress";
import { useAnnounce } from "@/components/ui/Providers";
import type { Pose } from "@/components/visuals/Mascot";

export const DEPTHS = ["intuition", "student", "rigorous"] as const;
export type Depth = (typeof DEPTHS)[number];

type Ctx = {
  active: string | null;
  setActive: (id: string | null) => void;
  depth: Depth;
  setDepth: (d: Depth) => void;
  mascot: { pose: Pose; say?: string };
  react: (pose: Pose, say?: string) => void;
  /** Report a solved exercise/task once; awards XP and cheers. */
  solve: (taskId: string) => void;
};

const noop = () => {};
const LessonCtx = createContext<Ctx>({
  active: null,
  setActive: noop,
  depth: "student",
  setDepth: noop,
  mascot: { pose: "idle" },
  react: noop,
  solve: noop,
});

export function LessonProvider({ children }: { children: React.ReactNode }) {
  const [active, setActive] = useState<string | null>(null);
  const [depth, setDepth] = useState<Depth>("intuition");
  const [mascot, setMascot] = useState<Ctx["mascot"]>({ pose: "wave", say: "Hi, I'm Dot! Poke anything that glows." });
  const solved = useRef(new Set<string>());
  const timer = useRef<ReturnType<typeof setTimeout>>(undefined);
  const announce = useAnnounce();

  const react = useCallback((pose: Pose, say?: string) => {
    setMascot({ pose, say });
    clearTimeout(timer.current);
    timer.current = setTimeout(() => setMascot({ pose: "idle" }), 3500);
  }, []);

  const solve = useCallback(
    (id: string) => {
      if (solved.current.has(id)) return;
      solved.current.add(id);
      addXp(10);
      react("cheer", "Yes! +10 XP");
      announce("Correct. Plus 10 XP.");
    },
    [react, announce],
  );

  const value = useMemo(
    () => ({ active, setActive, depth, setDepth, mascot, react, solve }),
    [active, depth, mascot, react, solve],
  );
  return <LessonCtx.Provider value={value}>{children}</LessonCtx.Provider>;
}

export const useLesson = () => useContext(LessonCtx);

/** Two-way link between a formula symbol and a visual element. */
export function useLink(id: string | undefined) {
  const { active, setActive } = useLesson();
  return {
    on: !!id && active === id,
    props: id
      ? { onPointerEnter: () => setActive(id), onPointerLeave: () => setActive(null), "data-link-el": id }
      : {},
  };
}

/** Link colour slot 1–5 → CSS var. */
export const linkColor = (n: number | undefined) => (n ? `var(--link-${n})` : "var(--ink)");
