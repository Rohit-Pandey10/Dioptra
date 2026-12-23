# Dioptra Test UI — Design System (`DESIGN.md`)

Single source of truth for the local `.eml` testing UI in `ui/`.
All values are mirrored as CSS custom properties in `ui/src/styles/tokens.css`.

## 1. Aesthetic Direction
- **Tone:** Precision optical/security inspection instrument (light Linear / Stripe / Vercel Geist caliber). Full-bleed split-pane desktop shell (`100dvh`) built on single `1px` architectural hairlines rather than nested floating rounded cards.
- **Audience:** Dioptra engineers testing `POST /api/v1/scan/inline` against sample and real `.eml` files.
- **Density:** High-signal, zero wasted whitespace, primary action **always pinned above the fold** (`⌘↵` / `Ctrl+Enter`). Clean vertical stack down to `320px`.
- **Security Posture:** Offline-first (zero external fonts, CDNs, or images). All email content is treated as hostile: plain-text only, zero HTML rendering, zero clickable links, zero remote images.

## 2. Color Tokens
### Surfaces & Hairlines
| Token | Value | Usage |
| :--- | :--- | :--- |
| `--color-bg` | `#ffffff` | Primary inspection canvas & header |
| `--color-rail` | `#f8f9fb` | Edge-to-edge left intake pane |
| `--color-surface` | `#ffffff` | Elevated control fill (active tab, inputs) |
| `--color-surface-subtle` | `#f1f3f6` | Hover rows, inset strips, code header |
| `--color-surface-code` | `#f6f7f9` | Hostile plain-text `.eml` editor & JSON view |
| `--color-border` | `#e4e7ec` | Structural `1px` hairline dividers |
| `--color-border-strong` | `#cfd5df` | Input borders, button borders, hover edges |

### Ink
| Token | Value | Usage |
| :--- | :--- | :--- |
| `--color-ink` | `#0f1419` | Primary headings, verdict, hero numerals |
| `--color-ink-secondary` | `#3f4756` | Body copy, reasons, table descriptions |
| `--color-ink-muted` | `#667085` | Filenames, metadata, `not available` labels |

### Control Accent (Restrained Obsidian)
| Token | Value | Usage |
| :--- | :--- | :--- |
| `--color-accent` | `#111827` | Primary scan button, active tab bar |
| `--color-accent-hover` | `#1f2937` | Primary button hover |
| `--color-accent-ink` | `#ffffff` | Text on primary button |
| `--color-focus` | `#1d4ed8` | Keyboard focus-visible ring |

### Semantic Status (Verdict & System States)
All foreground/background pairs maintain >= 4.5:1 contrast.
| State | Surface | Accent Bar / Border | Ink | Soft Bg | Meaning |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `pass` | `#f2faf5` | `#1f7a44` / `#b7e1c6` | `#114b29` | `#dff3e7` | Low risk (only when mask is non-zero) |
| `ambiguous` | `#fffaf0` | `#b87307` / `#ecd098` | `#6e4200` | `#fcedcd` | Ambiguous; queued for Tier-2 |
| `flag` | `#fff6f0` | `#c24c0e` / `#efc2a3` | `#7c2d06` | `#fce4d4` | Suspicious (`[0.35, 0.85]` without URL) |
| `block` | `#fff3f3` | `#b92b2b` / `#ebbbbb` | `#7a1a1a` | `#fbdada` | High risk |
| `unassessed` | `#f3f4f6` | `#667085` / `#cbd2dc` | `#2c3545` | `#e4e7ec` | `No evidence - not assessed` (`[0,0,0]`) |
| `stub` | `#faf8f3` | `#c7b68a` / `#e3d9c0` | `#5c491c` | `#f0eadb` | Persistent stub-model notice bar |

## 3. Typography
Maximum 2 font families, zero remote requests:
- **Sans (`--font-sans`):** `-apple-system, BlinkMacSystemFont, "Segoe UI", "Helvetica Neue", Arial, sans-serif`
- **Mono (`--font-mono`):** `"SF Mono", ui-monospace, "Cascadia Code", "Liberation Mono", Menlo, Consolas, monospace`

Scale:
- `--text-2xs`: `0.6875rem` (11px) — micro uppercase labels, keycaps
- `--text-xs`: `0.75rem` (12px) — metadata, filenames, badges, JSON
- `--text-sm`: `0.8125rem` (13px) — controls, rows, tables
- `--text-base`: `0.9375rem` (15px) — prose, reasons, banner summary
- `--text-xl`: `1.5rem` (24px) — verdict headline
- `--text-kpi`: `1.75rem` (28px) — Analyst score numerals (`tabular-nums`)

## 4. Spacing, Radii & Elevation
- **Spacing scale:** `4px`, `8px`, `12px`, `16px`, `20px`, `24px`, `32px`.
- **Radii:** `--radius-xs: 3px` (keycaps, tiny dots), `--radius-sm: 5px` (badges, micro chips), `--radius-md: 7px` (buttons, inputs).
- **Elevation:** Flat architectural hairlines; zero nested card shadows. Subtle focus/active highlights only.

## 5. Motion
- Transitions `<= 180ms`, `ease-out`, composite properties (`opacity`, `transform`, `background-color`, `border-color`).
- Verdict mount uses a subtle `160ms` opacity + `4px` rise (`prefers-reduced-motion: reduce` disables all motion).

## 6. Hard UI Integrity Rules
1. Dynamically reflect backend `model_mode` / `engine_status` from `/api/v1/health` and `Verdict`: show green `Live models active (...)` when real models are loaded, or amber `Test build: stub scores, not real detection` / `Fallback stub active` when any Tier-1 engine is stubbed.
2. If `modality_mask` is `[0, 0, 0]` or `status === "no_evidence"`, display `No evidence - not assessed` with neutral `--color-unassessed-*` tokens — never `Low risk` or safe/green.
3. Missing/null scores (`p_fused`, `p_email`, `p_url`, `p_dom`) always render as `not available` — never `0`, `0%`, or safe.
4. Label each score with its actual runtime source (`DistilBERT INT8 ONNX`, `LightGBM (23-feat)`, `Meta-stacker (synthetic_paired)`, or `STUB - not a trained model`).
5. Hostile `.eml` text is plain text only. Zero `dangerouslySetInnerHTML`, zero `<a>` links, zero `<img>` tags.
