import type { Metadata } from "next";
import { Gallery } from "@/components/ui/Gallery";

export const metadata: Metadata = { title: "Component Gallery" };

export default function Components() {
  return (
    <div className="mx-auto max-w-4xl px-4 py-8">
      <h1 className="text-3xl font-bold">Component gallery</h1>
      <p className="mt-1 text-muted">
        Every reusable visual, live. All are props-driven, keyboard-operable and honour reduced motion. Full prop reference:{" "}
        <code className="font-mono">docs/lesson-authoring.md</code>.
      </p>
      <Gallery />
    </div>
  );
}
