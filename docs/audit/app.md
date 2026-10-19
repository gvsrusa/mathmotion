# Phase 3 — app-wide features (2026-10-18)

Script: `scripts/audit/app.mjs` (28 checks, real browser; `PORT=4500 node scripts/audit/app.mjs`).

| Area | What is checked | Result |
|---|---|---|
| Home | Start from zero → first lesson; all 215 lessons listed by level; level card → filtered map | ✅ |
| Navigation | every header link (desktop) navigates and is marked current; mobile nav at 375 px; Tab → "Skip to content" first; 404 page has a way home | ✅ |
| Search | Ctrl+K opens; "pythag" → lesson; Enter opens top hit; nonsense → "No matches"; **Escape closes** | 🔧 fixed: first Escape only cleared the text |
| Knowledge map | 215 stars drawn, clicking selects; list view lists all; `?target=` path → step navigates | ✅ (galaxy is pointer-only by design; list view is the keyboard version) |
| Paths | every "Start" button resolves to a real lesson | ✅ |
| Progress / XP | exercise gives XP; Mark complete persists across reload; header XP; /me reflects it | 🔧 fixed: /me threw a React hydration error (#418) whenever the visitor's date ≠ build date (heatmap used today's date while prerendering) |
| Review (spaced repetition) | completed lesson's questions appear; controls answer | ✅ |
| Theme / motion | toggles persist across reload | ✅ |
| Playground | all 128 controls respond (3 flagged were already-selected options); typed expressions plot in plotter/surface/field/Explain This | ✅ |
| Symbols, History, Progress pages | render, no errors | ✅ |
| Component gallery | every one of 202 demos mounts | 🔧 found: one crashing demo (SpringPendulum) blanked the **whole page**. Added a per-visual error boundary (`components/visuals/lazy.tsx` `safe()`, wired in `scripts/gen.mjs`) so a failing visual shows "hit a snag — Try again" instead; root cause handed to the L7 reviewer |
| Offline | Save all lessons → an unvisited lesson loads with the network off | ✅ |
| Web Workers under the service worker | fractal/heat visuals on a repeat visit | 🔧 fixed earlier in 1.0.0 (SW kept Turbopack's `#params=` hash) |

Also fixed centrally from reviewer reports: axis-label density on all Mafs planes at 375 px
(`Plane`/`CalcPlane`), figure titles no longer force-uppercased (turned α→A, λ→Λ), 44 px
touch targets for shared `Button`/`Slider`, check-mdx rule for single backslashes in JS strings,
keyboard snapping in `TransformPlayground` and `TriangleLab`.
