// (Imports use the @/ alias, not ./, because the bundler also copies this file as a static asset into out/ and tsc must still resolve it.)
// Web Worker running the explicit heat-equation scheme off the main thread (see HeatGrid.tsx).
import { HeatEngine, type HeatMsg } from "@/components/visuals/pde/heatEngine";

const engine = new HeatEngine();
self.onmessage = (e: MessageEvent<HeatMsg>) => {
  const snap = { ...engine.handle(e.data), worker: true };
  (self as unknown as Worker).postMessage(snap, [snap.u.buffer]);
};
