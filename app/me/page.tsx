import type { Metadata } from "next";
import { ProgressDash } from "@/components/ui/ProgressDash";

export const metadata: Metadata = { title: "My progress" };

export default function Me() {
  return (
    <div className="mx-auto max-w-5xl space-y-8 px-4 py-8">
      <header>
        <h1 className="text-3xl font-bold">My progress</h1>
        <p className="mt-1 text-muted">Saved on this device only.</p>
      </header>
      <ProgressDash />
    </div>
  );
}
