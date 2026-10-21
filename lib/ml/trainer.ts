// lib/ml/trainer.ts — the training engine behind useTrainer (runs inside trainer.worker.ts, or on the
// main thread as a fallback / in tests). Pure: no DOM, no timers. Message in → snapshot out.
import {
  accuracy, createNet, featurize, gridEval, makeOptimizer, makeRng, meanLoss, paramCount, trainEpoch,
  type ActName, type Feature, type LossName, type Net, type OptName, type OptState, type Pt, type Rng,
} from "./nn";

export type Problem = "classification" | "regression";

export type TrainerConfig = {
  /** hidden layer widths, e.g. [4, 2] */
  hidden: number[];
  activation: ActName;
  /** input features (Playground style) */
  features: Feature[];
  problem: Problem;
  /** classes for classification (2 = one sigmoid output; ≥ 3 = softmax) */
  classes: number;
  optimizer: OptName;
  lr: number;
  batch: number;
  l1: number;
  l2: number;
  dropout: number;
  seed: number;
  /** epochs trained per tick (≈ per snapshot) while playing */
  speed: number;
  /** output-heatmap resolution (n×n), 0 = off */
  grid: number;
  /** per-neuron thumbnail resolution, 0 = off */
  neuronGrid: number;
  /** playing stops by itself at this epoch (saves battery when a lesson is left open) */
  maxEpochs: number;
};

export const DEFAULT_CONFIG: TrainerConfig = {
  hidden: [4, 2], activation: "tanh", features: ["x", "y"], problem: "classification", classes: 2,
  optimizer: "sgd", lr: 0.03, batch: 10, l1: 0, l2: 0, dropout: 0, seed: 1, speed: 1, grid: 50, neuronGrid: 0, maxEpochs: 3000,
};

export type TrainerData = { train: Pt[]; test: Pt[] };

export type HistoryPoint = { epoch: number; train: number; test: number; trainAcc: number; testAcc: number };

export type Snapshot = {
  epoch: number;
  trainLoss: number;
  testLoss: number;
  /** NaN for regression */
  trainAcc: number;
  testAcc: number;
  /** loss/accuracy per recorded epoch (thinned to ≤ 400 points) */
  history: HistoryPoint[];
  sizes: number[];
  acts: ActName[];
  W: Float32Array[];
  b: Float32Array[];
  params: number;
  gridN: number;
  /** output over the plane, row-major, top row (y = +1) first; see gridEval for the multi-class packing */
  grid: Float32Array;
  mapN: number;
  /** every neuron's activation map (inputs first, then each layer), each mapN×mapN */
  maps: Float32Array[];
  /** true when the loss became NaN/∞ (learning rate too high): training stops */
  diverged: boolean;
};

export type TrainerMsg =
  | { cmd: "init"; config: Partial<TrainerConfig>; data: TrainerData }
  | { cmd: "config"; config: Partial<TrainerConfig> }
  | { cmd: "data"; data: TrainerData }
  | { cmd: "step"; epochs?: number }
  | { cmd: "reset"; seed?: number }
  | { cmd: "snapshot" };

const STRUCTURAL: (keyof TrainerConfig)[] = ["hidden", "activation", "features", "problem", "classes", "seed"];

export class TrainerEngine {
  cfg: TrainerConfig = { ...DEFAULT_CONFIG };
  data: TrainerData = { train: [], test: [] };
  net!: Net;
  opt!: OptState;
  rng!: Rng;
  epoch = 0;
  history: HistoryPoint[] = [];
  diverged = false;

  constructor(config: Partial<TrainerConfig> = {}, data?: TrainerData) {
    this.cfg = { ...DEFAULT_CONFIG, ...config };
    if (data) this.data = data;
    this.rebuild();
  }

  get loss(): LossName {
    return this.cfg.problem === "regression" ? "mse" : this.cfg.classes > 2 ? "softmax-ce" : "bce";
  }

  rebuild(seed = this.cfg.seed) {
    const c = this.cfg;
    const outputs = c.problem === "classification" && c.classes > 2 ? c.classes : 1;
    this.net = createNet({
      inputs: c.features.length, hidden: c.hidden, outputs, activation: c.activation, seed,
      output: c.problem === "regression" ? "linear" : outputs > 1 ? "linear" : "sigmoid",
    });
    this.opt = makeOptimizer({ kind: c.optimizer, lr: c.lr });
    this.rng = makeRng(seed * 7919 + 1);
    this.epoch = 0;
    this.history = [];
    this.diverged = false;
    this.record();
  }

  setConfig(patch: Partial<TrainerConfig>) {
    const before = this.cfg;
    this.cfg = { ...before, ...patch };
    const structural = STRUCTURAL.some((k) => k in patch && JSON.stringify(patch[k]) !== JSON.stringify(before[k]));
    if (structural) this.rebuild();
    else if (patch.optimizer && patch.optimizer !== before.optimizer) this.opt = makeOptimizer({ kind: this.cfg.optimizer, lr: this.cfg.lr });
    else this.opt.lr = this.cfg.lr;
  }

  private xs(pts: Pt[]) {
    return pts.map((p) => featurize(p.x, p.y, this.cfg.features));
  }

  /** Train `epochs` epochs (stops early on divergence). */
  train(epochs = 1) {
    if (this.diverged || !this.data.train.length) return;
    const X = this.xs(this.data.train);
    const Y = this.data.train.map((p) => p.label);
    for (let e = 0; e < epochs; e++) {
      const l = trainEpoch(this.net, X, Y, this.opt, { loss: this.loss, l1: this.cfg.l1, l2: this.cfg.l2, dropout: this.cfg.dropout, batch: this.cfg.batch, rng: this.rng });
      this.epoch++;
      if (!Number.isFinite(l) || l > 1e6) {
        this.diverged = true;
        break;
      }
    }
    this.record();
  }

  private record() {
    const { train, test } = this.data;
    const cls = this.cfg.problem === "classification";
    const lab = (ps: Pt[]) => ps.map((p) => p.label);
    const h: HistoryPoint = {
      epoch: this.epoch,
      train: meanLoss(this.net, this.xs(train), lab(train), this.loss),
      test: meanLoss(this.net, this.xs(test), lab(test), this.loss),
      trainAcc: cls ? accuracy(this.net, this.xs(train), lab(train)) : NaN,
      testAcc: cls ? accuracy(this.net, this.xs(test), lab(test)) : NaN,
    };
    if (this.history.at(-1)?.epoch === h.epoch) this.history[this.history.length - 1] = h;
    else this.history.push(h);
    // thin: keep the first point and every other point once we exceed 400
    if (this.history.length > 400) this.history = this.history.filter((_, i) => i === 0 || i % 2 === 1 || i === this.history.length - 1);
  }

  snapshot(): Snapshot {
    const c = this.cfg;
    const g = c.grid ? gridEval(this.net, c.grid, c.features) : { out: new Float32Array(0) };
    const m = c.neuronGrid ? gridEval(this.net, c.neuronGrid, c.features, true).maps : [];
    const h = this.history.at(-1)!;
    return {
      epoch: this.epoch,
      trainLoss: h.train,
      testLoss: h.test,
      trainAcc: h.trainAcc,
      testAcc: h.testAcc,
      history: this.history.slice(),
      sizes: this.net.sizes.slice(),
      acts: this.net.acts.slice(),
      W: this.net.W.map((w) => w.slice()),
      b: this.net.b.map((v) => v.slice()),
      params: paramCount(this.net),
      gridN: c.grid,
      grid: g.out,
      mapN: c.neuronGrid,
      maps: m,
      diverged: this.diverged,
    };
  }

  handle(m: TrainerMsg): Snapshot {
    switch (m.cmd) {
      case "init":
        this.cfg = { ...DEFAULT_CONFIG, ...m.config };
        this.data = m.data;
        this.rebuild();
        break;
      case "config":
        this.setConfig(m.config);
        this.record();
        break;
      case "data":
        this.data = m.data;
        this.record();
        break;
      case "step":
        this.train(m.epochs ?? 1);
        break;
      case "reset":
        if (m.seed !== undefined) this.cfg.seed = m.seed;
        this.rebuild();
        break;
      case "snapshot":
        break;
    }
    return this.snapshot();
  }
}

/** Transferable buffers of a snapshot (so postMessage moves rather than copies them). */
export const snapshotBuffers = (s: Snapshot): ArrayBuffer[] =>
  [s.grid, ...s.maps, ...s.W, ...s.b].map((a) => a.buffer as ArrayBuffer).filter((b, i, all) => b.byteLength > 0 && all.indexOf(b) === i);
