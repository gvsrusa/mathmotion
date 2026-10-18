"use client";
import dynamic from "next/dynamic";
import type { ComponentType } from "react";
import { WhenVisible } from "@/components/ui/WhenVisible";

export const box = (h: number) =>
  function Loading() {
    return <div className="my-6 animate-pulse rounded-2xl border border-line bg-surface" style={{ height: h }} aria-hidden />;
  };

/** Client-only visual (Mafs, three.js, canvas sims) that also waits until it scrolls near view. */
export function onView<P extends object>(load: () => Promise<ComponentType<P>>, h: number) {
  const D = dynamic(load, { ssr: false, loading: box(h) });
  return function OnView(props: P) {
    return (
      <WhenVisible minHeight={h}>
        <D {...props} />
      </WhenVisible>
    );
  };
}
