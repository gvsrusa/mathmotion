"use client";
import dynamic from "next/dynamic";
import { WhenVisible } from "./WhenVisible";

// mathjs is ~180 kB gz: only fetch it when the box is about to be seen.
const ExplainThis = dynamic(() => import("./ExplainThis").then((m) => m.ExplainThis), { ssr: false });

export function LazyExplain(props: { initial?: string }) {
  return (
    <WhenVisible minHeight={180}>
      <ExplainThis {...props} />
    </WhenVisible>
  );
}
