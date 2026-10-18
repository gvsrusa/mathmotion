// Shared SVG arrow for the vector visuals (not a visual itself: no @visual tag).
export function Arrow({
  from,
  to,
  color,
  width = 3,
  dash,
  opacity,
  ...rest
}: { from: [number, number]; to: [number, number]; color: string; width?: number; dash?: string; opacity?: number } & Omit<React.SVGProps<SVGGElement>, "from" | "to">) {
  const dx = to[0] - from[0], dy = to[1] - from[1];
  const l = Math.hypot(dx, dy);
  if (l < 1e-6) return null;
  const ux = dx / l, uy = dy / l;
  const h = Math.min(14, l * 0.45) + width;
  const bx = to[0] - ux * h, by = to[1] - uy * h;
  const nx = -uy * h * 0.45, ny = ux * h * 0.45;
  return (
    <g opacity={opacity} {...rest}>
      <line x1={from[0]} y1={from[1]} x2={bx + ux * 2} y2={by + uy * 2} stroke={color} strokeWidth={width} strokeDasharray={dash} strokeLinecap="round" />
      <path d={`M${to[0]},${to[1]} L${bx + nx},${by + ny} L${bx - nx},${by - ny} Z`} fill={color} />
    </g>
  );
}
