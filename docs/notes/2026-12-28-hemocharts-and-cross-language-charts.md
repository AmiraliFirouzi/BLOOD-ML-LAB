# 2026-12-28: Hemocharts pilot and cross-language chart pipeline

## Context

As a Step 4 supplement we added per-language cost histories for linear and logistic regression,
a k-NN accuracy sweep for odd `k = 1..29`, run-to-run timing distributions for the benchmarks,
and a cross-algorithm summary chart; Step 5 added the k-means history and its runtime box plot. We tested `fcaravaca/hemocharts` (MIT), a
data-visualization package written in Blood, as the renderer for these comparison figures.

## Hemocharts findings

- **Pin the commit, not the old tag.** The workspace package name is `hemocharts` (package
  `packages/core`) and `hemocharts.svg` (package `packages/svg`), version `0.1.0`. The tag
  `v0.5.0-blood0.0.25` resolves to an older checkout that does not contain
  `packages/svg/png.blood` or `pdf.blood`; PNG export is only available on newer main commits.
  We pinned commit `82cee462831bbc43eb2f7b8a2c2420613a3d2427` with
  `Dep { name: ..., source: .Git { url: "https://github.com/fcaravaca/hemocharts.git", rev: "...", path: "packages/..." } }`
  in `charts/package.blood`; `blood pkg lock` wrote the hashes to the root `package.lock`
  (`hemocharts` blake3 `9f17596...`, `hemocharts.svg` `edf62a3...`).
- **`blood pkg fetch` is mandatory on a fresh cache.** Because the workspace now contains a
  package with external dependencies, `blood check` fails before fetching with
  `package.lock: hemocharts (...): missing or invalid package provenance receipt ... run blood pkg fetch`.
  `blood pkg fetch` with an empty `BLOOD_PKG_CACHE` succeeds (two verified dependencies), and
  every later command works. CI runs `blood pkg fetch` before `blood check`, and the docs list it
  as the first command after checkout.
- **Dependency tests leak into bare `blood test`.** hemocharts core keeps 10 inline tests (`hemocharts.core ...`, `hemocharts.heatmap ...`, etc.) in its source, so bare `blood test` / `blood test --list` reported 68 tests (58 project + 10 dependency). All project commands therefore scope the run: `blood test ml tests/integration` (and with `--engine vm`, `--tag`, or `--list`) reports exactly that step's 58 registered tests (the suite is 70 tests as of Step 5).
- **What worked well.**
  - `Chart.render(theme)` returns a laid-out `Frame`; `hemocharts.svg.png(frame)` returns
    `Vec<u8>` PNG bytes (written with `std.sys.Fs.write`), and `hemocharts.svg.svg_named`
    produces SVG. No host graphics library or FFI is needed.
  - `Theme.blood()` (black `#090909` canvas, charcoal grid, off-white text) with a custom
    four-color palette matching the matplotlib figures (Blood `#ff4057`, C `#e3e1dd`, NumPy
    `#ffe6a3`, Python `#ff8fb1`), `Series.line` / `Series.bar`, `stroke_style` (`.Solid`,
    `.Dashed`, `.Dotted`, `.ShortDash`), `markers = false`, `stroke_width`, grouped category
    bars, `Axis { kind: .Log }`, and `boxplot(groups, opts, theme)` all behaved as documented.
    The resulting 860x460 PNGs are 10-35 KB and match the repository banner's dark Blood look.
  - Only `std.sys.Fs` is needed by the `charts` package (`caps: [.Fs]`); all drawing and PNG
    encoding stay in pure Blood. Helper functions that touch `std.sys.Fs` need
    `needs { std.sys.Fs }` in their own signature. Benchmark programs that read
    `std.os.args()` need the `.Env` capability.
- **Limitations and workarounds.**
  - A `Chart` has no title field and there is no subplot grid. Report captions serve as titles;
    the summary chart is a single figure.
  - Logarithmic axis tick labels are unreliable far below `1e-8`: on the linear-regression MSE
    history (3.58 down to `7.86e-32`) the `.Log` axis printed `0.00000001` and repeated `0` for
    smaller decades. We plot `log10(MSE)` on a linear axis for that figure (32 decades, clean
    labels); the logistic cross-entropy range (`0.1..0.7`) works correctly on `.Log`.
  - `boxplot` has no axis label/title support and always uses a linear value axis. We plot each
    timed sample divided by its implementation's median so all four languages share one
    dispersion scale, and explain the normalization in the caption; raw medians are in the tables.
  - When four language curves coincide, a single line hides the ones underneath. We draw Blood
    as a thicker solid base and C/NumPy/Python as dashed/dotted/short-dashed strokes; the separate
    parity chart quantifies the agreement.
  - There is no contour plot, so decision maps stay in matplotlib.
  - `fail .Malformed` is rejected because `std.Malformed` is a struct, not a variant; error sets
    can carry it as `std.Malformed`, and constructing it manually uses `fail std.Malformed { at: 0 }`.

## Resulting split

- `charts/main.blood` (package `charts`) renders twelve figures from
  `results/tmp/chart_data/`: linear and logistic cost histories, their relative-spread parity
  charts, the k-means inertia history, the k-NN accuracy sweep, five normalized runtime box
  plots, and the summary bars.
- The five Python `plot_<name>.py` scripts keep the data/fit/contour/loss/timing figures with
  matplotlib, sharing the dark Blood palette and axes style from `scripts/plot_style.py`.
  Both kinds live in `docs/results/figures/blood/`.
- `scripts/prepare_chart_data.py` is the single producer of chart inputs and
  `results/tmp/chart_checks.json`; it also enforces parity at every epoch/k and fails the run
  if any spread exceeds `1e-12`.
