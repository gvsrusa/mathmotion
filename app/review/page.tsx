import type { Metadata } from "next";
import { ReviewSession } from "@/components/ui/ReviewSession";

export const metadata: Metadata = { title: "Review" };

export default function Review() {
  return (
    <div className="mx-auto max-w-3xl space-y-8 px-4 py-8">
      <header>
        <h1 className="text-3xl font-bold">Review</h1>
        <p className="mt-1 text-muted">
          Questions from lessons you finished, mixed up and spaced out: right answers come back later, misses come back tomorrow.
        </p>
      </header>
      <ReviewSession />
    </div>
  );
}
