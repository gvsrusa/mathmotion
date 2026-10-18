"use client";
import { Coordinates, Mafs } from "mafs";

export type View = { x: [number, number]; y: [number, number] };

/** Themed Mafs canvas used by every 2D plot. */
/** `square` keeps 1 unit = 1 unit on both axes (circles stay round). */
export function Plane({ view, height = 340, square = false, children }: { view: View; height?: number; square?: boolean; children: React.ReactNode }) {
  return (
    <Mafs viewBox={{ x: view.x, y: view.y, padding: 0 }} height={height} preserveAspectRatio={square ? "contain" : false} zoom={false} pan={false}>
      <Coordinates.Cartesian subdivisions={false} />
      {children}
    </Mafs>
  );
}
