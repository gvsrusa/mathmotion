import katex from "katex";

export function tex(src: string, display = false) {
  return katex.renderToString(src, { displayMode: display, throwOnError: false, output: "htmlAndMathml" });
}

/** Plain text with inline $…$ math. */
export function MathText({ children, className }: { children: string; className?: string }) {
  const parts = children.split(/(\$[^$]+\$)/g);
  return (
    <span className={className}>
      {parts.map((p, i) =>
        p.startsWith("$") && p.endsWith("$") && p.length > 2 ? (
          <span key={i} dangerouslySetInnerHTML={{ __html: tex(p.slice(1, -1)) }} />
        ) : (
          <span key={i}>{p}</span>
        ),
      )}
    </span>
  );
}
