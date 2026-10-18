"use client";
import dynamic from "next/dynamic";

// Playground tools pull in mathjs; keep them out of the route's eager chunks so that
// prefetching /playground/ from the nav doesn't download it on every page.
export const Plotter = dynamic(() => import("./Plotter").then((m) => m.Plotter), { ssr: false });
export const ComplexMapper = dynamic(() => import("./ComplexMapper").then((m) => m.ComplexMapper), { ssr: false });
export const PlaygroundTools = dynamic(() => import("./PlaygroundTools").then((m) => m.PlaygroundTools), { ssr: false });
