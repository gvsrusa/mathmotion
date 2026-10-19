"use client";
import dynamic from "next/dynamic";
import { Component, type ComponentType } from "react";
import { WhenVisible } from "@/components/ui/WhenVisible";

export const box = (h: number) =>
  function Loading() {
    return <div className="my-6 animate-pulse rounded-2xl border border-line bg-surface" style={{ height: h }} aria-hidden />;
  };

/** Client-only visual (Mafs, three.js, canvas sims) that also waits until it scrolls near view. */
export function onView<P extends object>(load: () => Promise<ComponentType<P>>, h: number) {
  const D = dynamic(load, { ssr: false, loading: box(h) });
  return function OnView(props: P) {
    return (
      <WhenVisible minHeight={h}>
        <D {...props} />
      </WhenVisible>
    );
  };
}

/** Keeps one crashing visual from taking the whole lesson down; React still logs the error. */
class Boundary extends Component<{ name: string; children: React.ReactNode }, { failed: boolean }> {
  state = { failed: false };
  static getDerivedStateFromError() {
    return { failed: true };
  }
  render() {
    if (!this.state.failed) return this.props.children;
    return (
      <div role="alert" className="my-6 rounded-2xl border border-line bg-surface p-4 text-sm text-muted">
        This picture ({this.props.name}) hit a snag.{" "}
        <button type="button" className="text-accent underline" onClick={() => this.setState({ failed: false })}>
          Try again
        </button>
      </div>
    );
  }
}

export function safe<P extends object>(C: ComponentType<P>, name: string): ComponentType<P> {
  return function Safe(props: P) {
    return (
      <Boundary name={name}>
        <C {...props} />
      </Boundary>
    );
  };
}
