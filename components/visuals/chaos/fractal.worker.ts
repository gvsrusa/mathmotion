// Web Worker for FractalExplorer: computes smooth escape values progressively (coarse → fine) in row chunks.
// A newer job id cancels older ones between chunks. Not a visual (no `// @visual` line).
import { FRACTAL_CHUNK, FRACTAL_PASSES, fractalRows, type FractalChunk, type FractalJob } from "../../../lib/math/chaos";

const ctx = self as unknown as {
  onmessage: ((e: MessageEvent<FractalJob>) => void) | null;
  postMessage: (m: FractalChunk, transfer: Transferable[]) => void;
};

let current = 0;
const tick = () => new Promise<void>((r) => setTimeout(r, 0));

async function run({ id, spec }: FractalJob) {
  for (const step of FRACTAL_PASSES)
    for (let y = 0; y < spec.h; y += FRACTAL_CHUNK) {
      if (id !== current) return;
      const y1 = Math.min(spec.h, y + FRACTAL_CHUNK);
      const data = fractalRows(spec, y, y1, step);
      ctx.postMessage({ id, y0: y, y1, step, data }, [data.buffer]);
      await tick();
    }
}

ctx.onmessage = (e) => {
  current = e.data.id;
  void run(e.data);
};
