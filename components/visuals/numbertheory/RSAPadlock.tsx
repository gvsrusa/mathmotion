"use client";
// @visual ssr
// @height 680
import { useId, useMemo, useState } from "react";
import { Button, Frame, Slider, useRaf } from "../shared";
import { decodeNum, encodeText, gcd, isPrime, modPow, multiplicativeOrder, rsaKey } from "@/lib/math/numbertheory";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

export type RSAPadlockProps = {
  /** "rsa": toy RSA with small primes · "fermat": watch a^1, a^2, … a^(n−1) on a clock of n hours */
  mode?: "rsa" | "fermat";
  /** RSA primes and public exponent */
  p?: number;
  q?: number;
  e?: number;
  /** RSA message (letters A–Z and spaces, up to 8) */
  message?: string;
  /** Fermat: base a and modulus n */
  a?: number;
  n?: number;
  title?: string;
  /**
   * on (rsa): "n" · "phi" · "d" · "cipher" (ciphertext of the first letter) · "roundtrip" (1 when every letter
   * decrypts back correctly). on (fermat): "fermat" (a^(n−1) mod n) · "order" (hops until the first 1) · "nvalue" ·
   * "liar" (1 when n is composite yet a^(n−1) ≡ 1 for a base 1 < a < n − 1: a Fermat liar).
   */
  task?: TaskSpec & { on?: "n" | "phi" | "d" | "cipher" | "roundtrip" | "fermat" | "order" | "nvalue" | "liar" };
};

const PRIMES = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47];
const S = 300;
const C = S / 2;
const RW = 118;

function Padlock({ open, x, y }: { open: boolean; x: number; y: number }) {
  return (
    <g transform={`translate(${x},${y})`} aria-hidden>
      <path d={open ? "M-11,-4 V-16 a11,11 0 0 1 22,0 V-12" : "M-11,-4 V-16 a11,11 0 0 1 22,0 V-4"} fill="none" stroke="var(--accent)" strokeWidth={4} transform={open ? "translate(0,-6)" : undefined} />
      <rect x={-16} y={-5} width={32} height={26} rx={4} fill="var(--accent)" />
      <circle cx={0} cy={6} r={3.5} fill="var(--surface)" />
      <rect x={-1.5} y={7} width={3} height={8} fill="var(--surface)" />
    </g>
  );
}

/** Points of the orbit b^1 … b^k mod n on a wheel of n positions. */
function Wheel({ n, base, hops, color, label, extra, mark }: { n: number; base: number; hops: number; color: string; label: string; extra?: React.ReactNode; mark?: number }) {
  const ang = (v: number) => -Math.PI / 2 + (2 * Math.PI * v) / n;
  // rounded so server and browser render identical attributes (no hydration mismatch from last-digit trig noise)
  const r2 = (x: number) => Math.round(x * 100) / 100;
  const pt = (v: number, r = RW) => [r2(C + r * Math.cos(ang(v))), r2(C + r * Math.sin(ang(v)))] as const;
  const pts: number[] = [];
  let v = 1 % n;
  for (let i = 0; i < hops; i++) {
    v = (v * base) % n;
    pts.push(v);
  }
  const d = pts.map((p, i) => `${i ? "L" : "M"}${pt(p)[0].toFixed(1)},${pt(p)[1].toFixed(1)}`).join("");
  const showTicks = n <= 120;
  const lab = n <= 40;
  const last = pts[pts.length - 1];
  return (
    <svg viewBox={`0 0 ${S} ${S}`} className="mx-auto w-full max-w-sm" role="img" aria-label={label}>
      <circle cx={C} cy={C} r={RW} fill="none" stroke="var(--line)" strokeWidth={2} />
      {showTicks &&
        Array.from({ length: n }, (_, i) => (
          <g key={i}>
            <circle cx={pt(i)[0]} cy={pt(i)[1]} r={n > 60 ? 1.2 : 2} fill="var(--muted)" />
            {lab && (
              <text x={pt(i, RW + 14)[0]} y={pt(i, RW + 14)[1] + 4} fontSize={n > 24 ? 10 : 12} textAnchor="middle" fill={i === 1 ? "var(--ok)" : "var(--muted)"}>
                {i}
              </text>
            )}
          </g>
        ))}
      <circle cx={pt(1)[0]} cy={pt(1)[1]} r={5} fill="none" stroke="var(--ok)" strokeWidth={2} />
      <path d={d} fill="none" stroke={color} strokeOpacity={0.55} strokeWidth={1.3} />
      {mark !== undefined && <circle cx={pt(mark)[0]} cy={pt(mark)[1]} r={6} fill="var(--link-1)" />}
      {pts.length > 0 && <circle cx={pt(last)[0]} cy={pt(last)[1]} r={7} fill={color} stroke="var(--surface)" strokeWidth={2} />}
      {extra}
    </svg>
  );
}

/**
 * Toy RSA as a padlock and an exponent wheel. Pick primes p, q and an exponent e: n = pq, φ = (p−1)(q−1) and the
 * private key d = e⁻¹ mod φ appear. Each letter (A = 1 … Z = 26) is a number m; encrypting hops round a wheel of n
 * positions, multiplying by m each hop, e times: c = mᵉ mod n (padlock shuts). Decrypting hops cᵈ and lands back
 * on m (padlock opens) because ed ≡ 1 (mod φ). The "fermat" mode shows the engine underneath: on a clock of n hours
 * the powers a¹, a², … land on 1 at a^(n−1) whenever n is prime (Fermat's little theorem); a composite n usually
 * misses. Links: "m" message (1), "e" public key (2), "d" private key (4), "n" modulus (3), "c" ciphertext (5).
 */
export function RSAPadlock({ mode = "rsa", p: p0 = 5, q: q0 = 11, e: e0 = 3, message = "HI", a: a0 = 3, n: n0 = 7, title, task }: RSAPadlockProps) {
  const [pi, setPi] = useState(Math.max(0, PRIMES.indexOf(p0)));
  const [qi, setQi] = useState(Math.max(0, PRIMES.indexOf(q0)));
  const p = PRIMES[pi];
  const q = PRIMES[qi];
  const phi = (p - 1) * (q - 1);
  const validE = useMemo(() => Array.from({ length: Math.max(0, phi - 2) }, (_, i) => i + 2).filter((x) => gcd(x, phi) === 1), [phi]);
  const [eWant, setEWant] = useState(e0);
  const e = validE.includes(eWant) ? eWant : (validE.find((x) => x >= eWant) ?? validE[validE.length - 1] ?? 0);
  const key = rsaKey(p, q, e);
  const [msg, setMsg] = useState(message.toUpperCase().slice(0, 8));
  const nums = encodeText(msg);
  const [li, setLi] = useState(0);
  const [phase, setPhase] = useState<"plain" | "enc" | "locked" | "dec" | "open">("plain");
  const [prog, setProg] = useState(0);
  const [fa, setFa] = useState(a0);
  const [fn, setFn] = useState(n0);
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const inputId = useId();
  const lm = useLink("m");
  const le = useLink("e");
  const ld = useLink("d");
  const ln = useLink("n");
  const lc = useLink("c");

  const N = key.n;
  const d = key.d ?? 0;
  const m = nums[Math.min(li, nums.length - 1)] ?? 0;
  const c = key.ok ? modPow(m, e, N) : 0;
  const back = key.ok ? modPow(c, d, N) : 0;
  const rows = nums.map((x) => {
    const cc = key.ok ? modPow(x, e, N) : NaN;
    return { m: x, c: cc, back: key.ok ? modPow(cc, d, N) : NaN };
  });
  const roundtrip = key.ok && N > 26 && rows.length > 0 && rows.every((r) => r.back === r.m);

  // fermat
  const fermatVal = modPow(fa, fn - 1, fn);
  const ord = multiplicativeOrder(fa, fn);

  const value = (() => {
    switch (task?.on) {
      case "n":
        return N;
      case "phi":
        return phi;
      case "d":
        return key.ok ? d : NaN;
      case "cipher":
        return key.ok ? rows[0]?.c ?? NaN : NaN;
      case "roundtrip":
        return roundtrip ? 1 : 0;
      case "fermat":
        return fermatVal;
      case "order":
        return ord;
      case "nvalue":
        return fn;
      case "liar":
        return !isPrime(fn) && fermatVal === 1 && fa > 1 && fa < fn - 1 ? 1 : 0;
      default:
        return mode === "fermat" ? fermatVal : N;
    }
  })();
  const done = useTask(task, value);

  const hopsNow = phase === "enc" ? Math.round(prog * e) : phase === "dec" ? Math.round(prog * d) : 0;
  useRaf(phase === "enc" || phase === "dec", (dt) => {
    const np = prog + dt / 2.2;
    if (np >= 1) {
      setProg(1);
      if (phase === "enc") {
        setPhase("locked");
        announce(`Locked: ${m} to the power ${e} mod ${N} is ${c}.`);
      } else {
        setPhase("open");
        announce(`Unlocked: ${c} to the power ${d} mod ${N} is ${back}, the letter ${decodeNum(back)}.`);
      }
    } else setProg(np);
  });
  const encrypt = () => {
    if (!key.ok) return;
    if (reduced) {
      setPhase("locked");
      setProg(1);
      return announce(`Locked: ${m}^${e} mod ${N} = ${c}.`);
    }
    setProg(0);
    setPhase("enc");
  };
  const decrypt = () => {
    if (!key.ok) return;
    if (reduced) {
      setPhase("open");
      setProg(1);
      return announce(`Unlocked: ${c}^${d} mod ${N} = ${back}.`);
    }
    setProg(0);
    setPhase("dec");
  };
  const resetAnim = () => {
    setPhase("plain");
    setProg(0);
  };

  if (mode === "fermat") {
    const prime = isPrime(fn);
    return (
      <Frame
        title={title ?? "Fermat's little theorem on a clock"}
        desc={`n = ${fn} (${prime ? "prime" : "not prime"}), a = ${fa}. a^(n−1) mod n = ${fermatVal}. ${ord ? `Powers first return to 1 after ${ord} steps.` : "a shares a factor with n, so the powers never reach 1."}`}
        controls={
          <>
            <Slider label="n (hours)" value={fn} min={2} max={60} color="var(--link-3)" onChange={(v) => {
                setFn(v);
                setFa((x) => Math.min(x, v - 1) || 1);
              }} />
            <Slider label="a (base)" value={fa} min={1} max={Math.max(1, fn - 1)} color="var(--link-1)" onChange={setFa} />
          </>
        }
      >
        <TaskBanner task={task} done={done} />
        <p className="mb-1 text-center font-mono text-lg tabular-nums" aria-live="polite">
          <span style={{ color: "var(--link-1)" }}>{fa}</span>
          <sup>{fn - 1}</sup> mod <span style={{ color: "var(--link-3)" }}>{fn}</span> = <span style={{ color: fermatVal === 1 ? "var(--ok)" : "var(--bad)" }}>{fermatVal}</span>{" "}
          {fermatVal === 1 ? (prime ? "✓ prime, as Fermat promises" : "— passes, yet n is not prime (a liar!)") : `✗ so ${fn} is not prime (${fa} is a witness)`}
        </p>
        <Wheel n={fn} base={fa} hops={fn - 1} color="var(--accent)" label={`Powers of ${fa} modulo ${fn}, ${fn - 1} hops.`} />
        <p className="text-center font-mono text-sm tabular-nums text-muted">
          {Array.from({ length: Math.min(fn - 1, 24) }, (_, k) => modPow(fa, k + 1, fn)).join(" → ")}
          {fn - 1 > 24 ? " → …" : ""}
          {ord ? ` · first 1 after ${ord} hop${ord === 1 ? "" : "s"}` : ""}
        </p>
      </Frame>
    );
  }

  const hops = phase === "enc" ? hopsNow : phase === "locked" ? e : phase === "dec" ? hopsNow : phase === "open" ? d : 0;
  const wheelBase = phase === "dec" || phase === "open" ? c : m;
  const locked = phase === "locked" || phase === "enc" || phase === "dec";

  return (
    <Frame
      title={title ?? "RSA padlock"}
      desc={`p = ${p}, q = ${q}, n = ${N}, φ = ${phi}, e = ${e}, d = ${key.ok ? d : "none"}. Letter ${decodeNum(m)} = ${m} encrypts to ${c} and decrypts to ${back}.`}
      controls={
        <>
          <Slider label="p" value={pi} min={0} max={PRIMES.length - 1} format={(i) => String(PRIMES[i])} onChange={(i) => {
                setPi(i);
                resetAnim();
              }} />
          <Slider label="q" value={qi} min={0} max={PRIMES.length - 1} format={(i) => String(PRIMES[i])} onChange={(i) => {
                setQi(i);
                resetAnim();
              }} />
          {validE.length > 0 && (
            <Slider label="e" value={Math.max(0, validE.indexOf(e))} min={0} max={validE.length - 1} format={(i) => String(validE[i])} color="var(--link-2)" onChange={(i) => {
                setEWant(validE[i]);
                resetAnim();
              }} />
          )}
          <label htmlFor={inputId} className="flex items-center gap-2 text-sm">
            message
            <input
              id={inputId}
              value={msg}
              maxLength={8}
              onChange={(ev) => {
                setMsg(ev.target.value.toUpperCase().replace(/[^A-Z ]/g, ""));
                setLi(0);
                resetAnim();
              }}
              className="w-28 rounded-lg border border-line bg-surface px-2 py-1 font-mono text-ink"
            />
          </label>
          <div className="flex flex-wrap gap-2" role="group" aria-label="Letter to send">
            {nums.map((x, i) => (
              <Button key={i} pressed={li === i} onClick={() => {
                setLi(i);
                resetAnim();
              }}>
                {decodeNum(x) === " " ? "␣" : decodeNum(x)}
              </Button>
            ))}
          </div>
          <div className="flex flex-wrap gap-2">
            <Button onClick={encrypt}>lock: c = mᵉ</Button>
            <Button onClick={decrypt}>unlock: cᵈ</Button>
            <Button onClick={resetAnim}>↺</Button>
          </div>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="grid gap-x-4 font-mono text-sm tabular-nums sm:grid-cols-2">
        <p>
          <span style={{ color: "var(--link-3)" }} {...ln.props}>
            n = {p}·{q} = {N}
          </span>{" "}
          · φ = {p - 1}·{q - 1} = {phi}
        </p>
        <p>
          <span style={{ color: "var(--link-2)" }} {...le.props}>
            public e = {e}
          </span>{" "}
          ·{" "}
          <span style={{ color: "var(--link-4)" }} {...ld.props}>
            private d = {key.ok ? d : "—"}
          </span>
          {key.ok && (
            <span className="text-muted">
              {" "}
              ({e}·{d} = {e * d} = {Math.floor((e * d) / phi)}·{phi} + 1)
            </span>
          )}
        </p>
      </div>
      {!key.ok && <p className="text-sm text-bad">{key.reason}</p>}
      {key.ok && N <= 26 && <p className="text-sm text-bad">n = {N} is too small to hold the letters 1–26: pick bigger primes.</p>}
      <p className="my-1 text-center font-mono text-base tabular-nums" aria-live="polite">
        {phase === "dec" || phase === "open" ? (
          <>
            <span style={{ color: "var(--accent)" }}>{c}</span>
            <sup style={{ color: "var(--link-4)" }}>{d}</sup> mod {N} = <span style={{ color: "var(--link-1)" }}>{phase === "open" ? `${back} → ${decodeNum(back)}` : "…"}</span>
          </>
        ) : (
          <>
            <span style={{ color: "var(--link-1)" }} {...lm.props}>
              {decodeNum(m)} = {m}
            </span>
            : {m}
            <sup style={{ color: "var(--link-2)" }}>{e}</sup> mod {N} ={" "}
            <span style={{ color: "var(--accent)" }} {...lc.props}>
              {phase === "locked" ? c : "…"}
            </span>
          </>
        )}
      </p>
      {key.ok && (
        <Wheel
          n={N}
          base={wheelBase}
          hops={hops}
          color={phase === "dec" || phase === "open" ? "var(--link-4)" : "var(--accent)"}
          label={`Exponent wheel with ${N} positions: ${hops} hops multiplying by ${wheelBase}.`}
          mark={phase === "dec" || phase === "open" ? undefined : m}
          extra={<Padlock open={!locked} x={C} y={C} />}
        />
      )}
      <div className="mt-2 overflow-x-auto" tabIndex={0} aria-label="Message table">
        <table className="border-collapse font-mono text-sm tabular-nums">
          <tbody>
            <tr>
              <th scope="row" className="pr-2 text-left font-normal text-muted">
                letter
              </th>
              {rows.map((r, i) => (
                <td key={i} className="border border-line px-2 text-center">
                  {decodeNum(r.m) === " " ? "␣" : decodeNum(r.m)}
                </td>
              ))}
            </tr>
            <tr>
              <th scope="row" className="pr-2 text-left font-normal text-muted">
                m
              </th>
              {rows.map((r, i) => (
                <td key={i} className="border border-line px-2 text-center" style={{ color: "var(--link-1)" }}>
                  {r.m}
                </td>
              ))}
            </tr>
            <tr>
              <th scope="row" className="pr-2 text-left font-normal text-muted">
                c = mᵉ
              </th>
              {rows.map((r, i) => (
                <td key={i} className="border border-line px-2 text-center" style={{ color: "var(--accent)" }}>
                  {Number.isNaN(r.c) ? "—" : r.c}
                </td>
              ))}
            </tr>
            <tr>
              <th scope="row" className="pr-2 text-left font-normal text-muted">
                cᵈ
              </th>
              {rows.map((r, i) => (
                <td key={i} className="border border-line px-2 text-center" style={{ color: r.back === r.m ? "var(--ok)" : "var(--bad)" }}>
                  {Number.isNaN(r.back) ? "—" : decodeNum(r.back) === " " ? "␣" : decodeNum(r.back)}
                </td>
              ))}
            </tr>
          </tbody>
        </table>
      </div>
    </Frame>
  );
}

export const demo: RSAPadlockProps = { mode: "rsa", p: 5, q: 11, e: 3, message: "HI" };
