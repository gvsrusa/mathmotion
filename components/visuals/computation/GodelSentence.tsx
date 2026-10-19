"use client";
// @visual ssr
// @height 640
import { useMemo, useState } from "react";
import { Button, Frame } from "../shared";
import { GODEL_SYMBOLS, diagonalRow, godelDecode, godelNumber, primes } from "@/lib/math/computation";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLesson } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

type Mode = "encode" | "liar" | "diagonal";

export type GodelSentenceProps = {
  /** which panel opens first */
  mode?: Mode;
  /** show the tab bar to switch panels */
  tabs?: boolean;
  /** starting statement for the encoder, symbols separated by spaces, e.g. "0 = 0" */
  start?: string;
  /** size of the diagonal table (3–6) */
  size?: number;
  /** show the ready-made example statements in the encoder (default true; hide them when a task asks the learner to
   *  build one) */
  examples?: boolean;
  title?: string;
  /** on: "number" = Gödel number of the built statement; "length" = its symbol count; "cases" = cases explored in
   *  the liar panel (of 4); "checked" = rows compared with D in the diagonal panel; "decoded" = 1 when the decoder
   *  box holds a valid code */
  task?: TaskSpec & { on?: "number" | "length" | "cases" | "checked" | "decoded" };
};

type Case = { s: "liar" | "godel"; v: boolean };
const CASES: Record<"liar" | "godel", { sentence: string; yes: string; no: string; steps: [string[], string[]]; verdict: [string, string] }> = {
  liar: {
    sentence: "“This sentence is false.”",
    yes: "Suppose it is TRUE",
    no: "Suppose it is FALSE",
    steps: [
      ["It is true…", "…so what it says holds: it is false.", "True and false at once."],
      ["It is false…", "…so what it says fails: it is not false.", "So it is true. False and true at once."],
    ],
    verdict: ["contradiction", "contradiction"],
  },
  godel: {
    sentence: "G: “G has no proof in system F.”",
    yes: "Suppose F PROVES G",
    no: "Suppose F does NOT prove G",
    steps: [
      ["F proves G…", "…but G says it has no proof, so G is false.", "F proved a false sentence: F is unsound. A sound F can't do this."],
      ["F has no proof of G…", "…and that is exactly what G says.", "So G is TRUE — and F cannot prove it. No contradiction, just a gap."],
    ],
    verdict: ["impossible if F is sound", "true but unprovable"],
  },
};

/** "A sentence that talks about itself", in three playable panels.
 *  Encode: build a statement from the symbol keys; each symbol has a code number and the whole statement becomes
 *  one number 2^c₁·3^c₂·5^c₃·… (Gödel numbering) that can be factored back into the statement — so statements
 *  about numbers can be statements about statements. Liar: explore both cases of "this sentence is false" (a
 *  paradox) and of Gödel's "this sentence has no proof" (true but unprovable). Diagonal: a table of programs ×
 *  inputs (H = halts, ∞ = loops; tap to change). The rogue program D flips the diagonal, so it differs from every
 *  row — no halting-decider can exist. Links: "code" (1), "prime" (2), "number" (5), "diag" (5), "D" (4). */
export function GodelSentence({ mode: m0 = "encode", tabs = true, start = "0 = 0", size: sz = 5, examples = true, title = "The sentence machine", task }: GodelSentenceProps) {
  const [mode, setMode] = useState<Mode>(m0);
  const [syms, setSyms] = useState<string[]>(() => start.split(/\s+/).filter((s) => GODEL_SYMBOLS.some((x) => x.s === s)));
  const [dec, setDec] = useState("270");
  const [cases, setCases] = useState<Case[]>([]);
  const [show, setShow] = useState<Case | null>(null);
  const size = Math.max(3, Math.min(6, sz));
  const [table, setTable] = useState<boolean[][]>(() => Array.from({ length: size }, (_, i) => Array.from({ length: size }, (_, j) => ((i * 7 + j * 3 + i * j) % 3) !== 0)));
  const [checked, setChecked] = useState<number[]>([]);
  const [focus, setFocus] = useState<number | null>(null);
  const announce = useAnnounce();
  const { active, setActive } = useLesson();
  const link = (id: string) => ({ on: active === id, props: { onPointerEnter: () => setActive(id), onPointerLeave: () => setActive(null), "data-link-el": id } });
  const lCode = link("code"),
    lPrime = link("prime"),
    lNum = link("number"),
    lDiag = link("diag"),
    lD = link("D");

  const g = useMemo(() => (syms.length ? godelNumber(syms) : 0n), [syms]);
  const ps = primes(Math.max(1, syms.length));
  const decoded = useMemo(() => {
    if (!/^\d{1,60}$/.test(dec.trim())) return null;
    return godelDecode(BigInt(dec.trim()));
  }, [dec]);
  const D = diagonalRow(table);

  const value =
    task?.on === "length" ? syms.length : task?.on === "cases" ? cases.length : task?.on === "checked" ? checked.length : task?.on === "decoded" ? (decoded ? 1 : 0) : g <= BigInt(Number.MAX_SAFE_INTEGER) ? Number(g) : NaN;
  const done = useTask(task, value);

  const explore = (c: Case) => {
    setShow(c);
    if (!cases.some((x) => x.s === c.s && x.v === c.v)) setCases([...cases, c]);
    const info = CASES[c.s];
    announce(`${info.steps[c.v ? 0 : 1].join(" ")} Verdict: ${info.verdict[c.v ? 0 : 1]}.`);
  };
  const compare = (k: number) => {
    setFocus(k);
    if (!checked.includes(k)) setChecked([...checked, k]);
    announce(`D differs from P${k + 1} at input ${k + 1}: P${k + 1} ${table[k][k] ? "halts" : "loops"}, D ${D[k] ? "halts" : "loops"}.`);
  };
  const gs = g.toString();
  const shownSyms = syms.map((s) => GODEL_SYMBOLS.find((x) => x.s === s)!);

  const tabBar = tabs && (
    <div className="mb-3 flex flex-wrap gap-2" role="group" aria-label="panel">
      <Button pressed={mode === "encode"} onClick={() => setMode("encode")}>
        ① sentences → numbers
      </Button>
      <Button pressed={mode === "liar"} onClick={() => setMode("liar")}>
        ② liar vs Gödel
      </Button>
      <Button pressed={mode === "diagonal"} onClick={() => setMode("diagonal")}>
        ③ diagonal trick
      </Button>
    </div>
  );

  return (
    <Frame
      title={title}
      desc={
        mode === "encode"
          ? `Statement ${syms.join(" ") || "(empty)"} has Gödel number ${gs}.`
          : mode === "liar"
            ? `Explored ${cases.length} of 4 cases.`
            : `Diagonal table ${size} by ${size}. D's row: ${D.map((v) => (v ? "H" : "∞")).join(" ")}. Compared ${checked.length} rows.`
      }
    >
      <TaskBanner task={task} done={done} />
      {tabBar}
      {mode === "encode" && (
        <div>
          <div className="flex flex-wrap gap-1.5" role="group" aria-label="symbol keys" {...lCode.props}>
            {GODEL_SYMBOLS.map((s) => (
              <button
                key={s.s}
                type="button"
                onClick={() => syms.length < 12 && setSyms([...syms, s.s])}
                className="flex w-11 flex-col items-center rounded-lg border border-line py-1 hover:border-accent"
              >
                <span className="font-mono text-base">{s.s}</span>
                <span className="sr-only">({s.meaning}), code</span>
                <span className="font-mono text-xs" style={{ color: "var(--link-1)" }}>
                  {s.code}
                </span>
              </button>
            ))}
          </div>
          <div className="mt-2 flex flex-wrap gap-2">
            <Button onClick={() => setSyms(syms.slice(0, -1))}>⌫ undo</Button>
            <Button onClick={() => setSyms([])}>clear</Button>
            {examples && (
              <>
                <Button onClick={() => setSyms(["0", "=", "0"])}>0 = 0</Button>
                <Button onClick={() => setSyms(["S", "0", "=", "0"])}>S0 = 0</Button>
                <Button onClick={() => setSyms(["¬", "(", "0", "=", "S", "0", ")"])}>¬(0 = S0)</Button>
              </>
            )}
          </div>
          <div className="mt-3 overflow-x-auto" tabIndex={0} aria-label="encoding">
            <table className="font-mono text-sm">
              <tbody>
                <tr>
                  <th className="pr-2 text-left text-xs font-normal text-muted">symbol</th>
                  {shownSyms.map((s, i) => (
                    <td key={i} className="px-1.5 text-center text-lg">
                      {s.s}
                    </td>
                  ))}
                </tr>
                <tr {...lCode.props}>
                  <th className="pr-2 text-left text-xs font-normal text-muted">code</th>
                  {shownSyms.map((s, i) => (
                    <td key={i} className="px-1.5 text-center" style={{ color: "var(--link-1)", fontWeight: lCode.on ? 700 : 400 }}>
                      {s.code}
                    </td>
                  ))}
                </tr>
                <tr {...lPrime.props}>
                  <th className="pr-2 text-left text-xs font-normal text-muted">factor</th>
                  {shownSyms.map((s, i) => (
                    <td key={i} className="whitespace-nowrap px-1.5 text-center">
                      <span style={{ color: "var(--link-2)", fontWeight: lPrime.on ? 700 : 400 }}>{ps[i]}</span>
                      <sup style={{ color: "var(--link-1)" }}>{s.code}</sup>
                    </td>
                  ))}
                </tr>
              </tbody>
            </table>
          </div>
          <p className="mt-2 text-sm" {...lNum.props}>
            Gödel number:{" "}
            <span className="break-all font-mono" style={{ color: "var(--link-5)", fontWeight: lNum.on ? 700 : 400 }}>
              {syms.length ? gs : "—"}
            </span>{" "}
            {gs.length > 9 && <span className="text-muted">({gs.length} digits)</span>}
          </p>
          <div className="mt-3 rounded-lg border border-line p-2 text-sm">
            <label className="flex flex-wrap items-center gap-2">
              <span>Decode a number:</span>
              <input value={dec} onChange={(e) => setDec(e.target.value.replace(/\D/g, "").slice(0, 60))} inputMode="numeric" aria-label="number to decode" className="w-44 rounded border border-line bg-surface px-2 py-1 font-mono" />
            </label>
            <p className="mt-1 font-mono" aria-live="polite">
              {decoded ? (
                <>
                  → <span className="text-ok">{decoded.join(" ")}</span>
                </>
              ) : (
                <span className="text-muted">→ not the number of any statement (gap in the primes, or an unused code)</span>
              )}
            </p>
          </div>
        </div>
      )}
      {mode === "liar" && (
        <div className="grid gap-3 sm:grid-cols-2">
          {(["liar", "godel"] as const).map((s) => {
            const info = CASES[s];
            return (
              <div key={s} className="rounded-xl border border-line p-3">
                <p className="mb-2 font-semibold">{info.sentence}</p>
                <div className="flex flex-wrap gap-2">
                  <Button pressed={show?.s === s && show.v} onClick={() => explore({ s, v: true })}>
                    {info.yes}
                  </Button>
                  <Button pressed={show?.s === s && !show.v} onClick={() => explore({ s, v: false })}>
                    {info.no}
                  </Button>
                </div>
                {show?.s === s && (
                  <ol className="mt-2 list-decimal space-y-0.5 pl-5 text-sm" aria-live="polite">
                    {info.steps[show.v ? 0 : 1].map((t) => (
                      <li key={t}>{t}</li>
                    ))}
                    <li className={`list-none font-semibold ${info.verdict[show.v ? 0 : 1].startsWith("true") ? "text-ok" : "text-bad"}`}>⇒ {info.verdict[show.v ? 0 : 1]}</li>
                  </ol>
                )}
              </div>
            );
          })}
          <p className="text-sm text-muted sm:col-span-2">
            Cases explored: <span className="font-mono">{cases.length}/4</span>
            {cases.length === 4 && " — the liar has no consistent truth value; G does: true, but out of F's reach."}
          </p>
        </div>
      )}
      {mode === "diagonal" && (
        <div>
          <p className="mb-2 text-sm text-muted">Row = program, column = input. Tap a cell to change H (halts) / ∞ (loops forever).</p>
          <div className="overflow-x-auto" tabIndex={0} aria-label="halting table">
            <table className="mx-auto font-mono text-sm">
              <thead>
                <tr className="text-muted">
                  <td />
                  {table.map((_, j) => (
                    <th key={j} className="px-1 font-normal">
                      in {j + 1}
                    </th>
                  ))}
                  <td />
                </tr>
              </thead>
              <tbody>
                {table.map((row, i) => (
                  <tr key={i}>
                    <th className="pr-2 font-normal">P{i + 1}</th>
                    {row.map((v, j) => {
                      const diag = i === j;
                      const lit = focus === i && diag;
                      return (
                        <td key={j} className="p-0.5" {...(diag ? lDiag.props : {})}>
                          <button
                            type="button"
                            onClick={() => setTable(table.map((r, a) => (a === i ? r.map((x, b) => (b === j ? !x : x)) : r)))}
                            aria-label={`P${i + 1} on input ${j + 1}: ${v ? "halts" : "loops"}`}
                            className="h-8 w-9 rounded border"
                            style={{
                              borderColor: diag ? "var(--link-5)" : "var(--line)",
                              borderWidth: diag ? (lDiag.on || lit ? 3 : 2) : 1,
                              background: lit ? "color-mix(in srgb, var(--accent) 25%, transparent)" : undefined,
                            }}
                          >
                            {v ? "H" : "∞"}
                          </button>
                        </td>
                      );
                    })}
                    <td className="pl-2">
                      <button
                        type="button"
                        aria-pressed={checked.includes(i)}
                        aria-label={`Is D the same as P${i + 1}?`}
                        onClick={() => compare(i)}
                        className="rounded-lg border border-line px-2 py-1 text-xs hover:border-accent aria-pressed:border-accent aria-pressed:text-accent"
                      >
                        = D?
                      </button>
                    </td>
                  </tr>
                ))}
                <tr {...lD.props}>
                  <th className="pr-2 pt-2 font-normal" style={{ color: "var(--link-4)" }}>
                    D
                  </th>
                  {D.map((v, j) => (
                    <td key={j} className="p-0.5 pt-2">
                      <span
                        className="flex h-8 w-9 items-center justify-center rounded border-2"
                        style={{ borderColor: "var(--link-4)", background: focus === j ? "color-mix(in srgb, var(--accent) 25%, transparent)" : undefined, borderWidth: lD.on ? 3 : 2 }}
                      >
                        {v ? "H" : "∞"}
                      </span>
                    </td>
                  ))}
                  <td />
                </tr>
              </tbody>
            </table>
          </div>
          <p className="mt-2 text-center text-sm" aria-live="polite">
            {focus !== null ? (
              <>
                No: on input {focus + 1}, P{focus + 1} {table[focus][focus] ? "halts" : "loops"} but D {D[focus] ? "halts" : "loops"}.
              </>
            ) : (
              "D does the opposite of the diagonal. Is D one of the rows?"
            )}
          </p>
          <p className="mt-1 text-center text-sm text-muted">
            Rows checked: <span className="font-mono">{checked.length}/{size}</span>
            {checked.length === size && " — D is on no row. If a halting-tester existed, D would be a real program, so it would need a row. Contradiction."}
          </p>
        </div>
      )}
    </Frame>
  );
}

export const demo: GodelSentenceProps = { mode: "encode" };
