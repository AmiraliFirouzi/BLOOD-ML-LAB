# Changelog

All notable changes to BLOOD ML LAB are documented here. Format follows Keep a Changelog; versions follow Semantic Versioning before 1.0 (minor versions may break compatibility).

## [0.1.0] - 2026-12-28

### Added

- Blood package `ml` with simple linear regression: closed-form ordinary least squares and batch gradient descent, with explicit `FitError` failures (`ml/linear_regression.blood`).
- 10 registered tests in three levels: unit, comprehensive, and integration (`docs/TESTS.md`); all passing natively and on the VM engine, with 0 lint findings.
- Cross-language benchmark on identical synthetic data (100k points, 200 epochs): Blood `--release`, C `-O3`, pure Python, and NumPy baselines; numerical parity checked within `1e-12`.
- `scripts/compare.py` comparison harness with Markdown table, parity check, and JSON output; `scripts/plot_linear_regression.py` generating three figures in `docs/results/figures/`.
- Report 1: simple linear regression with results, figures, limitations, and reproduction commands (`docs/results/linear-regression.md`).
- Reproducible setup scripts and documentation for Windows, Linux, and macOS (`scripts/env.ps1`, `scripts/env.sh`, `docs/SETUP.md`).
- CI workflows: Linux is blocking and Windows (experimental) is non-blocking in `.github/workflows/ci.yml`; macOS checks run in a separate weekly and manual workflow (`.github/workflows/ci-macos.yml`). Actions are pinned to full commit SHAs.
- Project charter and methodology (`docs/PROJECT.md`), roadmap (`docs/ROADMAP.md`), environment notes (`docs/notes/`), contributing guide, code of conduct, security policy, citation metadata, MIT license, and repository banner.
- GitHub Actions in CI pinned to full commit SHAs, with the reviewed versions recorded in comments.
