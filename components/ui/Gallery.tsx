"use client";
import * as V from "@/components/visuals";
import { LessonProvider } from "@/components/lesson/LessonContext";
import { Exercise } from "@/components/lesson/Exercise";

const ITEMS: { name: string; usage: string; el: React.ReactNode }[] = [
  { name: "Mascot", usage: '<Mascot pose="cheer" say="Hi!" />', el: <div className="flex flex-wrap gap-4">{(["idle", "wave", "point", "cheer", "think", "oops"] as const).map((p) => <V.Mascot key={p} pose={p} say={p} size={56} />)}</div> },
  { name: "LinkedFormula", usage: '<LinkedFormula tex="[[theta: \\theta]] = [[arc: s]]/[[radius: r]]" links={...} />', el: <><V.LinkedFormula tex="[[theta: \theta]] = \frac{[[arc: s]]}{[[radius: r]]}" links={{ theta: { c: 5, label: "θ" }, arc: { c: 3, label: "arc s" }, radius: { c: 4, label: "radius r" } }} /><V.UnitCircle radians /></> },
  { name: "FormulaMorph", usage: '<FormulaMorph frames={["\\cos\\pi | + | i | \\sin\\pi", "-1"]} />', el: <V.FormulaMorph frames={["\\cos\\pi | + | i | \\sin\\pi", "(-1) | + | i | \\cdot 0", "-1", "e^{i\\pi} | = | -1"]} /> },
  { name: "NumberLine", usage: '<NumberLine start={2} value={-3} mirror />', el: <V.NumberLine start={2} value={-3} mirror /> },
  { name: "UnitCircle", usage: '<UnitCircle wave="both" tan />', el: <V.UnitCircle wave="both" tan /> },
  { name: "FunctionPlot", usage: '<FunctionPlot exprs={["a*sin(x)"]} params={[{ name: "a", min: -3, max: 3, value: 1 }]} />', el: <V.FunctionPlot exprs={["a*sin(x)", "x/2"]} params={[{ name: "a", min: -3, max: 3, value: 1 }]} /> },
  { name: "SlopeExplorer", usage: "<SlopeExplorer />", el: <V.SlopeExplorer /> },
  { name: "SecantTangent", usage: '<SecantTangent expr="x^2/2" showDerivative />', el: <V.SecantTangent showDerivative /> },
  { name: "RiemannSum", usage: '<RiemannSum expr="x^2" a={0} b={2} />', el: <V.RiemannSum /> },
  { name: "SeriesBuilder (complex)", usage: '<SeriesBuilder mode="complex" />', el: <V.SeriesBuilder mode="complex" terms={6} /> },
  { name: "SeriesBuilder (real)", usage: '<SeriesBuilder mode="real" fn="sin" degree={5} />', el: <V.SeriesBuilder mode="real" degree={5} /> },
  { name: "ComplexPlane", usage: "<ComplexPlane movableW />", el: <V.ComplexPlane movableW /> },
  { name: "Helix3D", usage: "<Helix3D />", el: <V.Helix3D autoplay={false} /> },
  { name: "DotGroups", usage: "<DotGroups count={13} />", el: <V.DotGroups count={13} /> },
  { name: "FractionPizza", usage: "<FractionPizza numerator={3} denominator={8} />", el: <V.FractionPizza /> },
  { name: "PythagorasProof", usage: "<PythagorasProof a={3} b={4} />", el: <V.PythagorasProof /> },
  { name: "Exercise", usage: '<Exercise kind="choice" prompt="$i^2 = ?$" choices={["$1$", "$-1$"]} answer={1} />', el: <Exercise kind="choice" prompt="$i^2 = ?$" choices={["$1$", "$-1$", "$i$"]} answer={1} hint="Two quarter-turns." /> },
];

export function Gallery() {
  return (
    <LessonProvider>
      <nav aria-label="Components" className="mt-4 flex flex-wrap gap-2 text-sm">
        {ITEMS.map((i) => (
          <a key={i.name} href={`#${i.name.replace(/\W+/g, "-")}`} className="rounded-full border border-line px-3 py-1 hover:border-accent">{i.name}</a>
        ))}
      </nav>
      {ITEMS.map((i) => (
        <section key={i.name} id={i.name.replace(/\W+/g, "-")} aria-labelledby={`g-${i.name}`} className="scroll-mt-24 border-t border-line py-8">
          <h2 id={`g-${i.name}`} className="text-xl font-semibold">{i.name}</h2>
          <pre tabIndex={0} className="mt-2 overflow-x-auto rounded-lg bg-surface p-3 font-mono text-xs text-muted">{i.usage}</pre>
          {i.el}
        </section>
      ))}
    </LessonProvider>
  );
}
