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
          <Emph key={i} text={p} />
        ),
      )}
    </span>
  );
}

/** **bold** and *italic* inside plain-text prompts. */
function Emph({ text }: { text: string }) {
  return (
    <span>
      {text.split(/(\*\*[^*]+\*\*|\*[^*]+\*)/g).map((t, i) =>
        t.startsWith("**") && t.endsWith("**") && t.length > 4 ? (
          <strong key={i}>{t.slice(2, -2)}</strong>
        ) : t.startsWith("*") && t.endsWith("*") && t.length > 2 ? (
          <em key={i}>{t.slice(1, -1)}</em>
        ) : (
          t
        ),
      )}
    </span>
  );
}
