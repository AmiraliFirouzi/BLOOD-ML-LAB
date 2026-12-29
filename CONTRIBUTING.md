# Contributing to BLOOD ML LAB

Thank you for your interest in this research repository. Correctness, reproducibility, and honest reporting matter more here than the number of features.

## Before you start

1. Read [docs/PROJECT.md](docs/PROJECT.md) (charter, layout, coding rules, test policy, benchmark methodology) and [docs/TESTS.md](docs/TESTS.md).
2. Set up the toolchain with [docs/SETUP.md](docs/SETUP.md).
3. Check [docs/ROADMAP.md](docs/ROADMAP.md) for planned algorithms. For anything large, open an issue first so we can agree on scope.

## Adding an algorithm

An algorithm is accepted when it meets the full definition of done in [docs/PROJECT.md](docs/PROJECT.md#6-definition-of-done-for-an-algorithm):

1. `ml/<name>.blood` with a short mathematical description and `///` docs on public items.
2. `ml/<name>_tests.blood` with unit (`@tag("unit")`) and comprehensive (`@tag("comprehensive")`) tests.
3. `tests/integration/<name>_pipeline_tests.blood` with an end-to-end test (`@tag("integration")`) including a train/test split.
4. Every test registered in `docs/TESTS.md` with an ID, its exact name from `blood test ml tests/integration --list`, level, and guarantee.
5. `benchmarks/blood/<name>/` (`package.blood` with name `bench.<name>`, `main.blood` printing one `key=value` line with `fit_ns`).
6. Baselines in `benchmarks/python/` and `benchmarks/c/` sharing the dataset, hyperparameters, and update rule; only the fit is timed.
7. `scripts/plot_<name>.py` for the matplotlib figures, plus the untimed `--history` / `--sweep` modes when they apply (checked by `scripts/prepare_chart_data.py` and rendered by the `charts` package with hemocharts).
8. `docs/results/<name>.md` report with problem, mathematics, code, tests, protocol, results, figures, discussion, limitations, and reproduction commands; update the status in `docs/ROADMAP.md`.

Before opening a pull request, run:

```powershell
. .\scripts\env.ps1
blood pkg fetch
blood check
blood test ml tests/integration
blood test ml tests/integration --engine vm
blood lint
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build-benchmarks.ps1
python scripts\compare.py <name> --runs 20 --warmups 2
python scripts\plot_<name>.py
python scripts\test_harness.py
python scripts\check_docs.py
# after compare.py has been run for every benchmark in the README quick start:
python scripts\prepare_chart_data.py
blood run charts.main
```

## Reporting issues

- Include `blood --version`, your operating system, the exact command, and the full output.
- For benchmark issues, include machine details, date, number of runs, and whether the numerical parity check passed.
- API breakages or compiler bugs in Blood itself are valuable findings: record them in a dated `docs/notes/` entry when fixed or worked around.

## Pull requests

- Keep changes small and focused; write imperative commit messages explaining the why.
- Do not bump the pinned Blood version in an unrelated change.
- Public content is English only. Do not add personal paths, machine-specific files, binaries, or build outputs.
- Be respectful and follow the [Code of Conduct](CODE_OF_CONDUCT.md).
- Report limitations honestly: a single-machine micro-benchmark is not a general claim.
