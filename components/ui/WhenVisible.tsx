"use client";
import { useEffect, useRef, useState } from "react";

/** Renders children only once the placeholder scrolls within ~1 screen of the viewport. */
export function WhenVisible({ children, minHeight }: { children: React.ReactNode; minHeight: number }) {
  const ref = useRef<HTMLDivElement>(null);
  const [seen, setSeen] = useState(false);
  useEffect(() => {
    const el = ref.current!;
    const io = new IntersectionObserver(([e]) => e.isIntersecting && setSeen(true), { rootMargin: "600px 0px" });
    io.observe(el);
    return () => io.disconnect();
  }, []);
  if (seen) return <>{children}</>;
  return <div ref={ref} className="my-6 rounded-2xl border border-line bg-surface" style={{ minHeight }} aria-hidden />;
}
