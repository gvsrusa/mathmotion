"use client";
// Shared bits for the L0 Foundations visuals (not a visual itself: no @visual marker).

/** Big, kid-friendly button: ≥44 px touch target. */
export function BigButton({
  children,
  onClick,
  pressed,
  label,
  disabled,
  tone,
}: {
  children: React.ReactNode;
  onClick: () => void;
  pressed?: boolean;
  label?: string;
  disabled?: boolean;
  tone?: "accent";
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      aria-pressed={pressed}
      aria-label={label}
      disabled={disabled}
      className={`min-h-11 min-w-11 rounded-xl border px-3 py-2 text-base font-medium transition-colors hover:border-accent disabled:opacity-40 aria-pressed:border-accent aria-pressed:text-accent ${
        tone === "accent" ? "border-accent text-accent" : "border-line"
      }`}
    >
      {children}
    </button>
  );
}

/** Row of mutually exclusive mode buttons. */
export function ModeSwitch<T extends string>({
  value,
  options,
  onChange,
  label,
}: {
  value: T;
  options: { id: T; label: string }[];
  onChange: (v: T) => void;
  label: string;
}) {
  return (
    <div role="group" aria-label={label} className="flex flex-wrap gap-2">
      {options.map((o) => (
        <BigButton key={o.id} pressed={value === o.id} onClick={() => onChange(o.id)}>
          {o.label}
        </BigButton>
      ))}
    </div>
  );
}

/** Large readout line (equation under a visual). */
export function Readout({ children }: { children: React.ReactNode }) {
  return (
    <p className="w-full font-mono text-lg tabular-nums sm:text-xl" aria-live="polite">
      {children}
    </p>
  );
}
