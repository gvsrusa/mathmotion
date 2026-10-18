"use client";
import { useState } from "react";

/** Asks the service worker to download every lesson so the whole site works offline. */
export function SaveOffline() {
  const [state, setState] = useState<string | null>(null);
  const save = async () => {
    if (!("serviceWorker" in navigator)) return setState("Offline mode isn't supported in this browser.");
    const reg = await navigator.serviceWorker.register("/sw.js");
    const sw = reg.active ?? (await navigator.serviceWorker.ready).active;
    navigator.serviceWorker.addEventListener("message", (e) => {
      if (e.data?.type === "cache-progress") setState(e.data.done === e.data.total ? "All lessons saved for offline ✓" : `Saving… ${e.data.done}/${e.data.total}`);
    });
    setState("Saving…");
    sw?.postMessage({ type: "cache-lessons" });
  };
  return (
    <span className="inline-flex items-center gap-2">
      <button type="button" onClick={save} className="underline hover:text-accent">
        Save all lessons for offline
      </button>
      <span aria-live="polite">{state}</span>
    </span>
  );
}
