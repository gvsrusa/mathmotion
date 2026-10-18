"use client";
import { createContext, useCallback, useContext, useEffect, useRef, useState, useSyncExternalStore } from "react";

type Theme = "dark" | "light";
type Motion = "auto" | "full" | "reduce";
type Prefs = {
  theme: Theme;
  motion: Motion;
  setTheme: (t: Theme) => void;
  setMotion: (m: Motion) => void;
  announce: (msg: string) => void;
};

const PrefsCtx = createContext<Prefs>({
  theme: "dark",
  motion: "auto",
  setTheme: () => {},
  setMotion: () => {},
  announce: () => {},
});

function store<T extends string>(key: string, value: T) {
  try {
    localStorage.setItem(key, value);
  } catch {}
}

export function Providers({ children }: { children: React.ReactNode }) {
  const [theme, setThemeState] = useState<Theme>("dark");
  const [motion, setMotionState] = useState<Motion>("auto");
  const [message, setMessage] = useState("");
  const timer = useRef<ReturnType<typeof setTimeout>>(undefined);

  useEffect(() => {
    const root = document.documentElement;
    /* eslint-disable react-hooks/set-state-in-effect -- sync from attributes set by the pre-paint script */
    setThemeState((root.dataset.theme as Theme) || "dark");
    setMotionState((root.dataset.motion as Motion) || "auto");
    /* eslint-enable react-hooks/set-state-in-effect */
    // Register after load + a pause so the ~10 MB offline precache never competes with first paint.
    if ("serviceWorker" in navigator && process.env.NODE_ENV === "production") {
      const register = () => setTimeout(() => navigator.serviceWorker.register("/sw.js").catch(() => {}), 4000);
      if (document.readyState === "complete") register();
      else window.addEventListener("load", register, { once: true });
    }
  }, []);

  const setTheme = useCallback((t: Theme) => {
    document.documentElement.dataset.theme = t;
    store("mm:theme", t);
    setThemeState(t);
  }, []);
  const setMotion = useCallback((m: Motion) => {
    if (m === "auto") delete document.documentElement.dataset.motion;
    else document.documentElement.dataset.motion = m;
    store("mm:motion", m);
    setMotionState(m);
  }, []);
  // Debounced so dragging a slider doesn't flood screen readers.
  const announce = useCallback((msg: string) => {
    clearTimeout(timer.current);
    timer.current = setTimeout(() => setMessage(msg), 350);
  }, []);

  return (
    <PrefsCtx.Provider value={{ theme, motion, setTheme, setMotion, announce }}>
      {children}
      <div aria-live="polite" aria-atomic="true" className="sr-only">
        {message}
      </div>
    </PrefsCtx.Provider>
  );
}

export const usePrefs = () => useContext(PrefsCtx);
export const useAnnounce = () => useContext(PrefsCtx).announce;

function subscribeMotion(cb: () => void) {
  const mq = matchMedia("(prefers-reduced-motion: reduce)");
  mq.addEventListener("change", cb);
  const mo = new MutationObserver(cb);
  mo.observe(document.documentElement, { attributes: true, attributeFilter: ["data-motion"] });
  return () => {
    mq.removeEventListener("change", cb);
    mo.disconnect();
  };
}
function reducedNow() {
  const m = document.documentElement.dataset.motion;
  if (m === "reduce") return true;
  if (m === "full") return false;
  return matchMedia("(prefers-reduced-motion: reduce)").matches;
}

/** True when animations should show static key frames (OS setting or user toggle). */
export function useReducedMotion(): boolean {
  return useSyncExternalStore(subscribeMotion, reducedNow, () => false);
}
