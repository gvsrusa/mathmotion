"use client";
import { useEffect, useMemo, useRef, useState } from "react";
import gsap from "gsap";
import { Mascot, type Pose } from "@/components/visuals/Mascot";
import { useReducedMotion } from "@/components/ui/Providers";
import { c } from "@/lib/math/complex";
import { expPartialSums } from "@/lib/math/series";

const CX = 300;
const CY = 220;
const R = 110;
const W0 = 450;
const WW = 320;
const DIGITS = "3.14159265358979323846".split("");

/**
 * The opening scene from "Animation vs. Math", recreated: Dot walks onto the grid, a point
 * spins round the unit circle tracing a sine wave, the series Σ(iπ)ⁿ/n! spirals in, and
 * "e^{iπ} = −1" lands. Reduced motion shows the final frame.
 */
export function HeroScene() {
  const root = useRef<HTMLDivElement>(null);
  const reduced = useReducedMotion();
  const [pose, setPose] = useState<Pose>("idle");
  const [walking, setWalking] = useState(false);

  const spiral = useMemo(
    () => expPartialSums(c(0, Math.PI), 16).map((s) => [CX + s.re * R * 0.36, CY - s.im * R * 0.36] as const),
    [],
  );
  const spiralD = "M" + [[CX, CY] as const, ...spiral].map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(" L");
  const waveD = useMemo(() => {
    const p: string[] = [];
    for (let i = 0; i <= 100; i++) p.push(`${(W0 + (i / 100) * WW).toFixed(1)},${(CY - R * Math.sin((i / 100) * 2 * Math.PI)).toFixed(1)}`);
    return "M" + p.join(" L");
  }, []);
  const end = spiral[spiral.length - 1];

  useEffect(() => {
    const el = root.current!;
    const q = gsap.utils.selector(el);
    if (reduced) {
      gsap.set(q(".draw"), { strokeDashoffset: 0 });
      gsap.set(q(".pop, .digit"), { opacity: 1, scale: 1 });
      return;
    }
    const ctx = gsap.context(() => {
      const angle = { t: 0 };
      const runner = el.querySelector<SVGCircleElement>(".runner")!;
      const radius = el.querySelector<SVGLineElement>(".radius")!;
      const place = () => {
        const x = CX + R * Math.cos(angle.t);
        const y = CY - R * Math.sin(angle.t);
        runner.setAttribute("cx", String(x));
        runner.setAttribute("cy", String(y));
        radius.setAttribute("x2", String(x));
        radius.setAttribute("y2", String(y));
      };
      gsap.set(q(".draw"), { strokeDashoffset: (_: number, t: SVGGeometryElement) => t.getTotalLength() });
      gsap.set(q(".draw"), { strokeDasharray: (_: number, t: SVGGeometryElement) => t.getTotalLength() });
      gsap.set(q(".pop"), { opacity: 0, scale: 0.4, transformOrigin: "50% 50%" });
      gsap.set(q(".digit"), { opacity: 0 });
      gsap
        .timeline({ delay: 0.3 })
        .call(() => setWalking(true))
        .fromTo(q(".dot-walker"), { x: -260 }, { x: 0, duration: 1.6, ease: "power1.out" })
        .call(() => {
          setWalking(false);
          setPose("point");
        })
        .to(q(".circle"), { strokeDashoffset: 0, duration: 0.9, ease: "power2.inOut" }, "-=0.4")
        .to(angle, { t: 2 * Math.PI, duration: 2.2, ease: "none", onUpdate: place })
        .to(q(".wave"), { strokeDashoffset: 0, duration: 2.2, ease: "none" }, "<")
        .call(() => setPose("think"))
        .to(q(".spiral"), { strokeDashoffset: 0, duration: 2, ease: "power1.inOut" })
        .to(q(".pop"), { opacity: 1, scale: 1, duration: 0.6, ease: "back.out(2)", stagger: 0.15 })
        .call(() => setPose("cheer"))
        .to(q(".digit"), {
          opacity: (i: number) => 0.9 - i * 0.03,
          x: (i: number) => 260 + Math.cos(i * 1.7) * (40 + i * 8),
          y: (i: number) => -150 + Math.sin(i * 1.7) * (20 + i * 3),
          duration: 1.4,
          ease: "power3.out",
          stagger: 0.04,
        }, "<");
      place();
    }, el);
    return () => ctx.revert();
  }, [reduced]);

  return (
    <div ref={root} className="relative mx-auto w-full max-w-4xl">
      <svg viewBox="0 0 800 420" className="w-full" role="img" aria-label="A point spins around the unit circle and traces a sine wave; a spiral of arrows from the series of e to the i pi lands on minus one.">
        <line x1={CX - R - 40} x2={W0 + WW + 10} y1={CY} y2={CY} stroke="var(--line)" />
        <line x1={CX} x2={CX} y1={CY - R - 40} y2={CY + R + 40} stroke="var(--line)" />
        <circle className="draw circle" cx={CX} cy={CY} r={R} fill="none" stroke="var(--ink)" strokeWidth={2} />
        <path className="draw wave" d={waveD} fill="none" stroke="var(--link-2)" strokeWidth={3} />
        <path className="draw spiral" d={spiralD} fill="none" stroke="var(--accent)" strokeWidth={3} strokeLinejoin="round" />
        <line className="radius" x1={CX} y1={CY} x2={CX + R} y2={CY} stroke="var(--link-4)" strokeWidth={2} />
        <circle className="runner" cx={CX + R} cy={CY} r={8} fill="var(--accent)" />
        <g className="pop">
          <circle cx={end[0]} cy={end[1]} r={9} fill="var(--ink)" />
        </g>
        <g className="pop">
          <text x={end[0] - 14} y={end[1] - 22} textAnchor="end" fontSize={34} fill="var(--ink)" fontFamily="KaTeX_Main, serif" fontStyle="italic">
            e<tspan dy={-14} fontSize={22}>iπ</tspan>
            <tspan dy={14} fontStyle="normal"> = −1</tspan>
          </text>
        </g>
        <g fontFamily="var(--font-glyph)" fontSize={16} fill="var(--accent)">
          {DIGITS.map((d, i) => (
            <text key={i} className="digit" x={CX} y={CY} textAnchor="middle" opacity={0}>
              {d}
            </text>
          ))}
        </g>
        <text className="pop" x={CX + R + 20} y={CY + R + 30} textAnchor="middle" fontSize={16} fill="var(--muted)" fontFamily="var(--font-glyph)">
          A = πr²
        </text>
      </svg>
      <div className="dot-walker pointer-events-none absolute bottom-[6%] left-[4%] w-[12%]">
        <Mascot pose={reduced ? "cheer" : pose} walking={walking} size={72} />
      </div>
    </div>
  );
}
