"use client";
import { useState } from "react";

/** Asks the service worker to download every lesson so the whole site works offline. */
export function SaveOffline() {
  const [state, setState] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const save = async () => {
    if (!("serviceWorker" in navigator)) return setState("Offline mode isn't supported in this browser.");
    setSaving(true);
    setState("Saving…");
    const progress = (e: MessageEvent) => {
      if (e.data?.type !== "cache-progress") return;
      const { done, total, failed } = e.data;
      if (done < total) return setState(`Saving… ${done}/${total}`);
      navigator.serviceWorker.removeEventListener("message", progress);
      setSaving(false);
      setState(failed ? "Some lessons couldn't be saved. Check your connection and storage, then retry." : "All lessons saved for offline ✓");
    };
    try {
      await navigator.serviceWorker.register("/sw.js");
      const sw = (await navigator.serviceWorker.ready).active;
      if (!sw) throw new Error("No active worker");
      navigator.serviceWorker.addEventListener("message", progress);
      sw.postMessage({ type: "cache-lessons" });
    } catch {
      navigator.serviceWorker.removeEventListener("message", progress);
      setSaving(false);
      setState("Couldn't start offline saving. Please retry.");
    }
  };
  return (
    <span className="inline-flex items-center gap-2">
      <button type="button" onClick={save} disabled={saving} className="underline hover:text-accent">
        Save all lessons for offline
      </button>
      <span aria-live="polite">{state}</span>
    </span>
  );
}
