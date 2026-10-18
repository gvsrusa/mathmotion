// Small finite categories given by objects, arrows and a composition table; functors between them;
// naturality squares for list functions (the List functor on Set).

export type Arrow = { name: string; src: string; tgt: string };
export type Category = {
  objects: string[];
  arrows: Arrow[]; // includes identities "id_X"
  /** comp["g∘f"] = name of g∘f (g after f). Identity laws are built in. */
  comp: Record<string, string>;
};

export const idName = (x: string) => `id_${x}`;

/** Build a category: identities are added automatically; `comp` lists only non-identity composites. */
export function makeCategory(objects: string[], arrows: Arrow[], comp: Record<string, string> = {}): Category {
  return { objects, arrows: [...objects.map((o) => ({ name: idName(o), src: o, tgt: o })), ...arrows], comp };
}

export const arrow = (C: Category, name: string) => {
  const a = C.arrows.find((x) => x.name === name);
  if (!a) throw new Error(`no arrow ${name}`);
  return a;
};

/** g ∘ f (first f, then g), or null if not composable / not in the table. */
export function compose(C: Category, g: string, f: string): string | null {
  const A = arrow(C, f);
  const B = arrow(C, g);
  if (A.tgt !== B.src) return null;
  if (f === idName(A.src)) return g;
  if (g === idName(B.tgt)) return f;
  return C.comp[`${g}∘${f}`] ?? null;
}

/** Composite of a path of arrows listed in the order they are travelled. */
export function pathComposite(C: Category, path: string[]): string | null {
  if (!path.length) return null;
  let acc: string | null = path[0];
  for (const g of path.slice(1)) {
    if (acc === null) return null;
    acc = compose(C, g, acc);
  }
  return acc;
}

export const homSet = (C: Category, x: string, y: string) => C.arrows.filter((a) => a.src === x && a.tgt === y).map((a) => a.name);

/** Check closure under composition, identity and associativity laws. Returns the list of problems. */
export function checkCategory(C: Category): string[] {
  const bad: string[] = [];
  for (const f of C.arrows)
    for (const g of C.arrows) {
      if (f.tgt !== g.src) continue;
      const gf = compose(C, g.name, f.name);
      if (!gf) bad.push(`${g.name}∘${f.name} undefined`);
      else if (arrow(C, gf).src !== f.src || arrow(C, gf).tgt !== g.tgt) bad.push(`${g.name}∘${f.name} has wrong ends`);
      for (const h of C.arrows) {
        if (g.tgt !== h.src || !gf) continue;
        const hg = compose(C, h.name, g.name);
        const l = compose(C, h.name, gf);
        const r = hg ? compose(C, hg, f.name) : null;
        if (l !== r) bad.push(`(${h.name}∘${g.name})∘${f.name} ≠ ${h.name}∘(${g.name}∘${f.name})`);
      }
    }
  return bad;
}

/** Commutative square A→B→D vs A→C→D (the two paths give the same arrow), with an optional second diagonal. */
export function squareCategory(commutes: boolean): Category {
  const arrows: Arrow[] = [
    { name: "f", src: "A", tgt: "B" },
    { name: "g", src: "B", tgt: "D" },
    { name: "h", src: "A", tgt: "C" },
    { name: "k", src: "C", tgt: "D" },
  ];
  if (commutes) return makeCategory(["A", "B", "C", "D"], [...arrows, { name: "d", src: "A", tgt: "D" }], { "g∘f": "d", "k∘h": "d" });
  return makeCategory(
    ["A", "B", "C", "D"],
    [...arrows, { name: "d", src: "A", tgt: "D" }, { name: "e", src: "A", tgt: "D" }],
    { "g∘f": "d", "k∘h": "e" },
  );
}

/** X →u Y →v Z with w = v∘u: the "free composable pair". */
export const triangleCategory = () =>
  makeCategory(
    ["X", "Y", "Z"],
    [
      { name: "u", src: "X", tgt: "Y" },
      { name: "v", src: "Y", tgt: "Z" },
      { name: "w", src: "X", tgt: "Z" },
    ],
    { "v∘u": "w" },
  );

/** A group as a one-object category: rotations of a triangle, r^i ∘ r^j = r^{i+j mod 3}. */
export function cyclicCategory(n = 3): Category {
  const nm = (i: number) => (i === 0 ? idName("•") : `r${i}`);
  const arrows: Arrow[] = Array.from({ length: n - 1 }, (_, i) => ({ name: nm(i + 1), src: "•", tgt: "•" }));
  const comp: Record<string, string> = {};
  for (let i = 1; i < n; i++) for (let j = 1; j < n; j++) comp[`${nm(i)}∘${nm(j)}`] = nm((i + j) % n);
  return makeCategory(["•"], arrows, comp);
}

export type FunctorMap = { obj: Record<string, string>; arr: Record<string, string> };

/**
 * Is F: C → D a functor? Checks F(f): F(src f) → F(tgt f), F(id_X) = id_{F X} and
 * F(g∘f) = F(g)∘F(f) for every composable pair. `arr` may omit identities.
 */
export function functorProblems(C: Category, D: Category, F: FunctorMap): string[] {
  const bad: string[] = [];
  const Fa = (a: string) => {
    const A = arrow(C, a);
    return a === idName(A.src) ? idName(F.obj[A.src]) : F.arr[a];
  };
  for (const a of C.arrows) {
    const img = Fa(a.name);
    const I = D.arrows.find((x) => x.name === img);
    if (!I) {
      bad.push(`F(${a.name}) is not set`);
      continue;
    }
    if (I.src !== F.obj[a.src] || I.tgt !== F.obj[a.tgt]) bad.push(`F(${a.name}) = ${img} should go ${F.obj[a.src]} → ${F.obj[a.tgt]}`);
  }
  if (bad.length) return bad;
  for (const f of C.arrows)
    for (const g of C.arrows) {
      if (f.tgt !== g.src) continue;
      const gf = compose(C, g.name, f.name)!;
      const lhs = Fa(gf);
      const rhs = compose(D, Fa(g.name), Fa(f.name));
      if (lhs !== rhs) bad.push(`F(${g.name}∘${f.name}) = ${lhs} but F(${g.name})∘F(${f.name}) = ${rhs}`);
    }
  return bad;
}

// ---------- naturality squares in Set: components List(X) → List(X) ----------

export const LIST_MAPS: Record<string, { label: string; f: (x: number) => number }> = {
  inc: { label: "x ↦ x + 1", f: (x) => x + 1 },
  dbl: { label: "x ↦ 2x", f: (x) => 2 * x },
  neg: { label: "x ↦ −x", f: (x) => -x },
  mod3: { label: "x ↦ x mod 3", f: (x) => ((x % 3) + 3) % 3 },
};

export const LIST_COMPONENTS: Record<string, { label: string; eta: (xs: number[]) => number[] }> = {
  reverse: { label: "reverse", eta: (xs) => [...xs].reverse() },
  take2: { label: "take 2", eta: (xs) => xs.slice(0, 2) },
  twice: { label: "xs ++ xs", eta: (xs) => [...xs, ...xs] },
  sort: { label: "sort", eta: (xs) => [...xs].sort((a, b) => a - b) },
  dedupe: { label: "remove duplicates", eta: (xs) => xs.filter((x, i) => xs.indexOf(x) === i) },
};

/** Both ways round the naturality square: η ∘ map f  vs  map f ∘ η. */
export function naturalitySquare(eta: string, f: string, xs: number[]) {
  const E = LIST_COMPONENTS[eta].eta;
  const F = LIST_MAPS[f].f;
  const down = E(xs.map(F));
  const right = E(xs).map(F);
  return { mapped: xs.map(F), eta: E(xs), down, right, commutes: down.length === right.length && down.every((v, i) => v === right[i]) };
}
