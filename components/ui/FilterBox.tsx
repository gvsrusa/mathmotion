"use client";
import { useState } from "react";

/** Hides server-rendered items whose data-search text doesn't contain the query. */
export function FilterBox({ target, label }: { target: string; label: string }) {
  const [q, setQ] = useState("");
  return (
    <input
      type="search"
      value={q}
      aria-label={label}
      placeholder={label}
      onChange={(e) => {
        const v = e.target.value.toLowerCase();
        setQ(e.target.value);
        document.querySelectorAll<HTMLElement>(`${target} [data-search]`).forEach((el) => {
          el.hidden = !!v && !el.dataset.search!.includes(v);
        });
      }}
      className="w-full rounded-lg border border-line bg-surface px-4 py-3"
    />
  );
}
