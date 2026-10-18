"use client";
import Link from "next/link";
import { useEffect, useRef, useState } from "react";
import { search, type Hit } from "@/lib/search";
import { t } from "@/lib/i18n";

const ICON: Record<Hit["kind"], string> = { lesson: "◆", symbol: "∑", path: "→" };

/** Native <dialog> command palette. Opens with ⌘K / Ctrl+K or "/". */
export function SearchDialog() {
  const ref = useRef<HTMLDialogElement>(null);
  const [q, setQ] = useState("");
  const [sel, setSel] = useState(0);
  const hits = search(q);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const typing = /input|textarea|select/i.test((e.target as HTMLElement).tagName);
      if (((e.metaKey || e.ctrlKey) && e.key === "k") || (e.key === "/" && !typing)) {
        e.preventDefault();
        ref.current?.showModal();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const close = () => ref.current?.close();

  return (
    <>
      <button
        type="button"
        onClick={() => ref.current?.showModal()}
        className="flex items-center gap-2 rounded-lg border border-line px-3 py-1.5 text-sm text-muted hover:border-accent"
        aria-keyshortcuts="Control+K Meta+K"
      >
        <span aria-hidden>⌕</span>
        <span className="sr-only sm:not-sr-only">{t("ui.search")}</span>
        <kbd aria-hidden className="hidden rounded border border-line px-1 font-mono text-[10px] md:inline">⌘K</kbd>
      </button>
      <dialog
        ref={ref}
        aria-label={t("ui.search")}
        className="m-auto mt-[10vh] w-[min(40rem,calc(100vw-2rem))] rounded-2xl border border-line bg-surface p-0 text-ink backdrop:bg-black/70"
        onClick={(e) => e.target === ref.current && close()}
      >
        <input
          autoFocus
          type="search"
          value={q}
          onChange={(e) => {
            setQ(e.target.value);
            setSel(0);
          }}
          onKeyDown={(e) => {
            // a search input's Escape only clears its text; close the palette in one press
            if (e.key === "Escape") close();
            else if (e.key === "ArrowDown") setSel((s) => Math.min(hits.length - 1, s + 1));
            else if (e.key === "ArrowUp") setSel((s) => Math.max(0, s - 1));
            else if (e.key === "Enter" && hits[sel]) {
              (document.getElementById(`hit-${sel}`) as HTMLAnchorElement | null)?.click();
            } else return;
            e.preventDefault();
          }}
          placeholder={t("ui.searchPlaceholder")}
          aria-label={t("ui.search")}
          aria-controls="search-results"
          className="w-full border-b border-line bg-transparent px-4 py-3 text-lg outline-none"
        />
        <ul id="search-results" className="max-h-[60vh] overflow-y-auto p-2">
          {q && hits.length === 0 && <li className="p-3 text-muted">{t("ui.noResults")}</li>}
          {hits.map((h, i) => (
            <li key={h.href}>
              <Link
                id={`hit-${i}`}
                href={h.href}
                onClick={close}
                className={`flex gap-3 rounded-lg p-3 ${i === sel ? "bg-surface-2" : ""}`}
                onMouseEnter={() => setSel(i)}
              >
                <span aria-hidden className="w-4 text-accent">{ICON[h.kind]}</span>
                <span>
                  <span className={h.built === false ? "text-muted" : ""}>{h.title}</span>
                  <span className="block text-xs text-muted">{h.sub}</span>
                </span>
              </Link>
            </li>
          ))}
        </ul>
      </dialog>
    </>
  );
}
