"use client";
// Lazy registry: each visual is its own chunk, loaded only on pages that render it.
// Heavy client-only visuals (Mafs, three.js, mathjs) also wait until they scroll near view.
import dynamic from "next/dynamic";
import type { ComponentType } from "react";
import { WhenVisible } from "@/components/ui/WhenVisible";

const box = (h: number) =>
  function Loading() {
    return <div className="my-6 animate-pulse rounded-2xl border border-line bg-surface" style={{ height: h }} aria-hidden />;
  };

// SVG visuals: server-rendered, then hydrated.
export const NumberLine = dynamic(() => import("./NumberLine").then((m) => m.NumberLine), { loading: box(160) });
export const UnitCircle = dynamic(() => import("./UnitCircle").then((m) => m.UnitCircle), { loading: box(360) });
export const DotGroups = dynamic(() => import("./DotGroups").then((m) => m.DotGroups), { loading: box(280) });
export const FractionPizza = dynamic(() => import("./FractionPizza").then((m) => m.FractionPizza), { loading: box(320) });
export const PythagorasProof = dynamic(() => import("./PythagorasProof").then((m) => m.PythagorasProof), { loading: box(440) });
export const FormulaMorph = dynamic(() => import("./FormulaMorph").then((m) => m.FormulaMorph), { loading: box(160) });
function onView<P extends object>(load: () => Promise<ComponentType<P>>, h: number) {
  const D = dynamic(load, { ssr: false, loading: box(h) });
  return function OnView(props: P) {
    return (
      <WhenVisible minHeight={h}>
        <D {...props} />
      </WhenVisible>
    );
  };
}

// Mafs measures the DOM and three.js needs WebGL: client only, loaded on view.
export const FunctionPlot = onView(() => import("./FunctionPlot").then((m) => m.FunctionPlot), 420);
export const RiemannSum = onView(() => import("./RiemannSum").then((m) => m.RiemannSum), 440);
export const SeriesBuilder = onView(() => import("./SeriesBuilder").then((m) => m.SeriesBuilder), 460);
export const ComplexPlane = onView(() => import("./ComplexPlane").then((m) => m.ComplexPlane), 440);
export const SlopeExplorer = onView(() => import("./SlopeExplorer").then((m) => m.SlopeExplorer), 420);
export const SecantTangent = onView(() => import("./SecantTangent").then((m) => m.SecantTangent), 440);
export const Helix3D = onView(() => import("./Helix3D").then((m) => m.Helix3D), 440);
export { LinkedFormula } from "./LinkedFormula";
export { Mascot } from "./Mascot";
