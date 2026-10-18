"use client";
// @visual ssr
import { motion, AnimatePresence } from "motion/react";
import { useReducedMotion } from "@/components/ui/Providers";

export type Pose = "idle" | "wave" | "point" | "cheer" | "think" | "oops";
type Pt = [number, number];
type Skeleton = { lh: Pt; rh: Pt; lf: Pt; rf: Pt; tilt: number };

const SHOULDER: Pt = [0, -30];
const HIP: Pt = [0, -6];

const POSES: Record<Pose, Skeleton> = {
  idle: { lh: [-11, -10], rh: [11, -10], lf: [-8, 22], rf: [8, 22], tilt: 0 },
  wave: { lh: [-11, -10], rh: [15, -52], lf: [-8, 22], rf: [8, 22], tilt: 6 },
  point: { lh: [-10, -12], rh: [27, -32], lf: [-8, 22], rf: [10, 22], tilt: 4 },
  cheer: { lh: [-16, -54], rh: [16, -54], lf: [-13, 20], rf: [13, 20], tilt: 0 },
  think: { lh: [-11, -10], rh: [5, -40], lf: [-8, 22], rf: [8, 22], tilt: -8 },
  oops: { lh: [-19, -38], rh: [19, -38], lf: [-8, 22], rf: [8, 22], tilt: 12 },
};

/** Elbow/knee: midpoint pushed sideways a little so limbs read as jointed. */
function limb(from: Pt, to: Pt, bend: number) {
  const mx = (from[0] + to[0]) / 2;
  const my = (from[1] + to[1]) / 2;
  const dx = to[0] - from[0];
  const dy = to[1] - from[1];
  const len = Math.hypot(dx, dy) || 1;
  return `M${from[0]},${from[1]} L${mx - (dy / len) * bend},${my + (dx / len) * bend} L${to[0]},${to[1]}`;
}

export type MascotProps = {
  pose?: Pose;
  /** Speech bubble text (also exposed to screen readers). */
  say?: string;
  walking?: boolean;
  size?: number;
  className?: string;
};

/** "Dot" — the orange stick-figure guide. */
export function Mascot({ pose = "idle", say, walking = false, size = 96, className }: MascotProps) {
  const reduced = useReducedMotion();
  const s = POSES[pose];
  const spring = reduced ? { duration: 0 } : { type: "spring" as const, stiffness: 260, damping: 18 };
  const walk = walking && !reduced;

  return (
    <div className={`relative inline-flex flex-col items-center ${className ?? ""}`}>
      <AnimatePresence>
        {say && (
          <motion.div
            key={say}
            initial={reduced ? false : { opacity: 0, y: 6, scale: 0.9 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0 }}
            className="mb-1 max-w-56 rounded-xl border border-line bg-surface px-3 py-1.5 text-sm text-ink shadow-lg"
          >
            {say}
          </motion.div>
        )}
      </AnimatePresence>
      <svg
        width={size}
        height={size * 1.4}
        viewBox="-32 -66 64 92"
        role="img"
        aria-label={`Dot the guide, ${pose}${say ? `: ${say}` : ""}`}
        className="overflow-visible"
      >
        <motion.g
          stroke="var(--accent)"
          strokeWidth={4}
          strokeLinecap="round"
          strokeLinejoin="round"
          fill="none"
          animate={walk ? { y: [0, -2, 0] } : { y: 0 }}
          transition={walk ? { repeat: Infinity, duration: 0.45 } : spring}
        >
          <motion.circle
            r={9}
            fill="var(--accent)"
            stroke="none"
            animate={{ cx: s.tilt / 3, cy: -45 }}
            transition={spring}
          />
          <line x1={SHOULDER[0]} y1={-36} x2={HIP[0]} y2={HIP[1]} />
          <motion.path animate={{ d: limb(SHOULDER, s.lh, -4) }} transition={spring} />
          <motion.path animate={{ d: limb(SHOULDER, s.rh, 4) }} transition={spring} />
          {walk ? (
            <>
              <motion.path
                animate={{ d: [limb(HIP, [-10, 22], 3), limb(HIP, [6, 22], 3), limb(HIP, [-10, 22], 3)] }}
                transition={{ repeat: Infinity, duration: 0.9 }}
              />
              <motion.path
                animate={{ d: [limb(HIP, [10, 22], -3), limb(HIP, [-6, 22], -3), limb(HIP, [10, 22], -3)] }}
                transition={{ repeat: Infinity, duration: 0.9 }}
              />
            </>
          ) : (
            <>
              <motion.path animate={{ d: limb(HIP, s.lf, 3) }} transition={spring} />
              <motion.path animate={{ d: limb(HIP, s.rf, -3) }} transition={spring} />
            </>
          )}
        </motion.g>
      </svg>
    </div>
  );
}

export const demo: MascotProps = { pose: "wave", say: "Hi, I'm Dot!" };
