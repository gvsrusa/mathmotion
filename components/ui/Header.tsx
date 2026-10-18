"use client";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { SearchDialog } from "./SearchDialog";
import { usePrefs } from "./Providers";
import { streak, useProgress } from "@/lib/progress";
import { t } from "@/lib/i18n";

const NAV = [
  ["/map/", "nav.map"],
  ["/paths/", "nav.paths"],
  ["/review/", "nav.review"],
  ["/playground/", "nav.playground"],
  ["/symbols/", "nav.symbols"],
  ["/history/", "nav.history"],
] as const;

export function Header() {
  const path = usePathname();
  const { theme, setTheme, motion, setMotion } = usePrefs();
  const p = useProgress();
  const days = streak(p.days);
  const reduced = motion === "reduce";
  return (
    <header className="sticky top-0 z-40 border-b border-line bg-bg/85 pt-[env(safe-area-inset-top,0px)] backdrop-blur">
      <a href="#main" className="sr-only focus:not-sr-only focus:absolute focus:left-2 focus:top-2 focus:rounded focus:bg-accent focus:px-3 focus:py-1 focus:text-accent-ink">
        {t("nav.skip")}
      </a>
      <div className="mx-auto flex max-w-6xl items-center gap-3 px-4 py-2.5">
        <Link href="/" className="flex items-center gap-2 font-mono font-bold">
          <svg width="18" height="24" viewBox="-12 -24 24 32" aria-hidden>
            <circle cx="0" cy="-17" r="5" fill="var(--accent)" />
            <path d="M0,-11 L0,0 M0,-8 L-6,-3 M0,-8 L6,-14 M0,0 L-5,7 M0,0 L5,7" stroke="var(--accent)" strokeWidth="2.5" strokeLinecap="round" fill="none" />
          </svg>
          <span>
            Math<span className="text-accent">Motion</span>
          </span>
        </Link>
        <nav aria-label="Main" className="ml-2 hidden gap-1 text-sm md:flex">
          {NAV.map(([href, key]) => (
            <Link key={href} href={href} aria-current={path.startsWith(href) ? "page" : undefined} className="rounded-md px-2.5 py-1 text-muted hover:text-ink aria-[current=page]:text-accent">
              {t(key)}
            </Link>
          ))}
        </nav>
        <div className="ml-auto flex items-center gap-2">
          <Link href="/me/" aria-current={path.startsWith("/me/") ? "page" : undefined} className="font-mono text-xs text-muted hover:text-ink aria-[current=page]:text-accent" title={days ? t("ui.streak", { days }) : undefined}>
            {p.xp > 0 ? t("ui.xp", { xp: p.xp }) : t("nav.me")}
            {days > 1 && ` · 🔥${days}`}
          </Link>
          <SearchDialog />
          <button
            type="button"
            onClick={() => setMotion(reduced ? "full" : "reduce")}
            aria-pressed={reduced}
            title={reduced ? t("ui.motion.reduce") : t("ui.motion.full")}
            className="rounded-lg border border-line px-2 py-1.5 text-sm"
          >
            <span aria-hidden>{reduced ? "◼" : "▶"}</span>
            <span className="sr-only">{t("ui.motion.reduce")}</span>
          </button>
          <button
            type="button"
            onClick={() => setTheme(theme === "dark" ? "light" : "dark")}
            className="rounded-lg border border-line px-2 py-1.5 text-sm"
            aria-label={`${t("ui.theme")}: ${theme === "dark" ? t("ui.theme.dark") : t("ui.theme.light")}`}
          >
            <span aria-hidden>{theme === "dark" ? "☾" : "☀"}</span>
          </button>
        </div>
      </div>
      <nav aria-label="Main mobile" className="flex gap-1 overflow-x-auto px-3 pb-2 text-sm md:hidden">
        {NAV.map(([href, key]) => (
          <Link key={href} href={href} aria-current={path.startsWith(href) ? "page" : undefined} className="shrink-0 rounded-md px-2.5 py-1 text-muted aria-[current=page]:text-accent">
            {t(key)}
          </Link>
        ))}
      </nav>
    </header>
  );
}
