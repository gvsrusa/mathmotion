"use client";
import { useState } from "react";

/**
 * Screenshot of a lesson's opening visual (scripts/thumbs.mjs), one image per theme;
 * CSS shows the one that matches data-theme, and a hidden lazy img is never fetched.
 * Lessons without a screenshot render nothing.
 */
export function Thumb({ id, className = "" }: { id: string; className?: string }) {
  const [missing, setMissing] = useState(false);
  if (missing) return null;
  return (
    <span aria-hidden className={`block overflow-hidden rounded-lg bg-surface-2 ${className}`}>
      {(["dark", "light"] as const).map((theme) => (
        // eslint-disable-next-line @next/next/no-img-element -- static export, images are already sized
        <img
          key={theme}
          src={`/thumbs/${id}-${theme}.jpg`}
          alt=""
          loading="lazy"
          decoding="async"
          onError={() => setMissing(true)}
          className={`thumb-${theme} h-full w-full object-contain`}
        />
      ))}
    </span>
  );
}
