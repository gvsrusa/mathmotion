"use client";
import { useEffect, useState } from "react";
import { usePathname, useRouter } from "next/navigation";
import { t } from "@/lib/i18n";

// history.length counts entries from other sites too, so track in-app navigations instead.
let lastPath: string | null = null;
let navigated = false;

// Smooth only for these explicit jumps (a global scroll-behavior would also animate every programmatic scrollTo).
function behavior(): ScrollBehavior {
  const m = document.documentElement.dataset.motion;
  return m === "reduce" || (m !== "full" && matchMedia("(prefers-reduced-motion: reduce)").matches) ? "auto" : "smooth";
}

/** Floating "back to top" (also records in-app navigation for BackButton) once the page is scrolled past a screen. Bottom-left: the lesson mascot owns bottom-right. */
export function BackToTop() {
  const [show, setShow] = useState(false);
  const path = usePathname();
  useEffect(() => {
    if (lastPath && lastPath !== path) navigated = true;
    lastPath = path;
  }, [path]);
  useEffect(() => {
    const on = () => setShow(window.scrollY > window.innerHeight);
    on();
    window.addEventListener("scroll", on, { passive: true });
    return () => window.removeEventListener("scroll", on);
  }, []);
  return (
    <button
      type="button"
      hidden={!show}
      // blur first: the button hides itself mid-scroll, and hiding a focused element cancels Chrome's smooth scroll
      onClick={(e) => {
        e.currentTarget.blur();
        window.scrollTo({ top: 0, behavior: behavior() });
      }}
      aria-label={t("ui.toTop")}
      title={t("ui.toTop")}
      className="fixed left-3 bottom-[calc(env(safe-area-inset-bottom,0px)+0.75rem)] z-30 h-11 w-11 rounded-full border border-line bg-surface text-lg shadow-lg hover:border-accent"
    >
      <span aria-hidden>↑</span>
    </button>
  );
}

/** Goes back if the user navigated within the app; a fresh deep link falls back to `href`. */
export function BackButton({ href = "/map/" }: { href?: string }) {
  const router = useRouter();
  return (
    <button
      type="button"
      onClick={() => (navigated ? router.back() : router.push(href))}
      className="mb-3 inline-flex items-center gap-1 rounded-lg border border-line px-2.5 py-1 text-sm text-muted hover:border-accent hover:text-ink"
    >
      <span aria-hidden>←</span> {t("ui.back")}
    </button>
  );
}

/** Jump to a section without pushing a history entry, so Back leaves the page instead of replaying anchors. */
export function AnchorLink({ id, className, children }: { id: string; className?: string; children: React.ReactNode }) {
  return (
    <a
      href={`#${id}`}
      className={className}
      onClick={(e) => {
        const el = document.getElementById(id);
        if (!el) return;
        e.preventDefault();
        el.scrollIntoView({ behavior: behavior() });
        history.replaceState(history.state, "", `#${id}`);
      }}
    >
      {children}
    </a>
  );
}
