"""Documentation hygiene checks for BLOOD ML LAB.

Checks:
  - relative Markdown links and images resolve;
  - no disallowed \\operatorname math macro outside code;
  - docs/TESTS.md summary counts match the registered rows and README/docs counts;
  - registered test names match `blood test ml tests/integration --list` when blood is on PATH;
  - package, citation, and top changelog versions agree;
  - known obsolete claims from earlier revisions are absent from reports;
  - personal absolute paths are absent from public Markdown and scripts.

Run: python scripts/check_docs.py
"""

import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

OBSOLETE_CLAIMS = (
    "raw normal-equation sums `n*sum(x^2) - sum(x)^2`",
    "A centered closed-form update is a possible follow-up",
    "summarizes all five",
    "all 21 parameters",
    "about `4M` multiply-adds",
    "no real dataset is benchmarked here",
    "All jobs fetch `hemocharts` from `package.lock` and regenerate the figures",
    "roughly `0.39 ns`",
    "in one unified session",
    "unified 20-run",
    "unified 2026-12-30 session",
    "compare.py k_nearest_neighbors_peak",
    "compare.py k_means_peak",
    "compare.py decision_tree_peak",
    "compare.py k_means_rust",
    "compare.py pca_rust",
    "compare.py mlp_rust",
    "compare_*_peak.json",
    "compare_*_rust.json",
    "at only five epochs",
    "at 38 epochs",
    "C and pure Python differ from Blood at five epochs",
    "about 272 KB",
    "about 1.1 MB",
    "3,115 lines",
    "4-component sweep within `2.3e-16`",
)


def public_markdown_files():
    for path in sorted(ROOT.rglob("*.md")):
        parts = path.relative_to(ROOT).parts
        if ".internal" in parts or path.name == "EVALUATION.md":
            continue
        if len(parts) >= 2 and parts[0] == "results" and parts[1] == "tmp":
            continue
        yield path


def strip_code(text):
    text = re.sub(r"```.*?```", "", text, flags=re.S)
    return re.sub(r"`[^`]*`", "", text)


def check_links(files):
    bad = []
    count = 0
    pattern = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
    for path in files:
        text = path.read_text(encoding="utf-8")
        for match in pattern.finditer(text):
            target = match.group(1).split()[0]
            if not target or target.startswith(("#", "http://", "https://", "mailto:")):
                continue
            count += 1
            local = target.split("#", 1)[0].replace("\\", "/")
            if not (path.parent / local).exists():
                bad.append(f"{path.relative_to(ROOT)}: {target}")
    return count, bad


def check_macros(files):
    bad = []
    for path in files:
        if "\\operatorname" in strip_code(path.read_text(encoding="utf-8")):
            bad.append(str(path.relative_to(ROOT)))
    return bad


def check_corrupted_table_math(files):
    """Guard against accidental replacement of ± by ? in numeric table cells."""
    bad = []
    for path in files:
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if line.startswith("|") and " ? " in line and any(ch.isdigit() for ch in line):
                bad.append(f"{path.relative_to(ROOT)}:{lineno}")
    return bad


def check_tests_registry():
    text = (ROOT / "docs/TESTS.md").read_text(encoding="utf-8")
    rows = []
    row_pattern = re.compile(
        r'^\|\s*([A-Z]+-[UCI]\d+)\s*\|\s*`([^`]+)`\s*\|\s*(unit|comprehensive|integration)\s*\|',
        re.M,
    )
    for match in row_pattern.finditer(text):
        rows.append(match.groups())
    ids = [row[0] for row in rows]
    names = [row[1] for row in rows]
    if len(set(ids)) != len(ids):
        raise SystemExit("docs check: duplicate test IDs in docs/TESTS.md")
    if len(set(names)) != len(names):
        raise SystemExit("docs check: duplicate test names in docs/TESTS.md")
    counts = Counter(row[2] for row in rows)
    total = len(rows)
    summary = {
        "unit": int(re.search(r"\| Unit \(`unit`\) \| (\d+) \|", text).group(1)),
        "comprehensive": int(re.search(r"\| Comprehensive \(`comprehensive`\) \| (\d+) \|", text).group(1)),
        "integration": int(re.search(r"\| Integration \(`integration`\) \| (\d+) \|", text).group(1)),
        "total": int(re.search(r"\| Total \| (\d+) \|", text).group(1)),
    }
    if summary["unit"] != counts["unit"] or summary["comprehensive"] != counts["comprehensive"]:
        raise SystemExit(f"docs check: unit/comprehensive counts disagree: {summary} vs {dict(counts)}")
    if summary["integration"] != counts["integration"] or summary["total"] != total:
        raise SystemExit(f"docs check: integration/total counts disagree: {summary} vs {total}")

    phrase = f"{total} registered tests"
    if phrase not in (ROOT / "README.md").read_text(encoding="utf-8"):
        raise SystemExit(f"docs check: README.md does not mention '{phrase}'")
    counts_phrase = f"{counts['unit']} unit, {counts['comprehensive']} comprehensive, {counts['integration']} integration"
    if counts_phrase not in (ROOT / "README.md").read_text(encoding="utf-8"):
        raise SystemExit(f"docs check: README.md does not contain '{counts_phrase}'")
    for report in sorted((ROOT / "docs/results").glob("*.md")):
        report_text = report.read_text(encoding="utf-8")
        if phrase not in report_text and f"All {total} project tests" not in report_text:
            raise SystemExit(f"docs check: {report.name} does not carry current test count {total}")
    return total, counts


def check_versions():
    package = re.search(
        r'version:\s*"([^"]+)"', (ROOT / "ml/package.blood").read_text(encoding="utf-8")
    ).group(1)
    citation = re.search(
        r'^version:\s*"([^"]+)"', (ROOT / "CITATION.cff").read_text(encoding="utf-8"), re.M
    ).group(1)
    changelog = re.search(
        r'^## \[([^\]]+)\]', (ROOT / "CHANGELOG.md").read_text(encoding="utf-8"), re.M
    ).group(1)
    versions = {"ml/package.blood": package, "CITATION.cff": citation, "CHANGELOG.md": changelog}
    if len(set(versions.values())) != 1:
        raise SystemExit(f"docs check: version mismatch: {versions}")
    return package


def check_obsolete_claims():
    bad = []
    for report in sorted((ROOT / "docs/results").glob("*.md")):
        text = report.read_text(encoding="utf-8")
        for claim in OBSOLETE_CLAIMS:
            if claim in text:
                bad.append(f"{report.name}: {claim!r}")
    for path in (ROOT / "README.md", ROOT / "docs/README.md"):
        text = path.read_text(encoding="utf-8")
        for claim in OBSOLETE_CLAIMS:
            if claim in text:
                bad.append(f"{path.relative_to(ROOT)}: {claim!r}")
    return bad


def check_registry_names():
    """When blood is available, compare --list names with docs/TESTS.md names."""
    blood = shutil.which("blood")
    if not blood:
        return None
    proc = subprocess.run(
        [blood, "test", "ml", "tests/integration", "--list"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    listed = set()
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line or line.startswith("query-v2") or line.startswith("ok "):
            continue
        match = re.match(r"^(?:ml\.|tests\.integration\.)(.*?)(?: \(depth .*\))?$", line)
        if match:
            listed.add(match.group(1))
    registry_text = (ROOT / "docs/TESTS.md").read_text(encoding="utf-8")
    registered = set(
        re.findall(r"^\|\s*[A-Z]+-[UCI]\d+\s*\|\s*`([^`]+)`\s*\|", registry_text, re.M)
    )
    missing = sorted(registered - listed)
    extra = sorted(listed - registered)
    if missing or extra:
        raise SystemExit(
            "docs check: test registry differs from blood --list; "
            f"missing={missing}, extra={extra}"
        )
    return len(listed)


def check_personal_paths():
    pattern = re.compile(r"[A-Za-z]:\\Users\\[A-Za-z0-9._-]+|/home/[A-Za-z0-9._-]+")
    bad = []
    candidates = list(public_markdown_files())
    for pattern_root in ("scripts/*.py", "scripts/*.ps1", "scripts/*.sh", ".github/workflows/*.yml"):
        candidates.extend(sorted(ROOT.glob(pattern_root)))
    for path in candidates:
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for i, line in enumerate(text.splitlines(), 1):
            if pattern.search(line):
                bad.append(f"{path.relative_to(ROOT)}:{i}")
    if bad:
        raise SystemExit("docs check: personal absolute paths found: " + ", ".join(bad))


def main():
    files = list(public_markdown_files())
    link_count, bad_links = check_links(files)
    bad_macros = check_macros(files)
    if bad_links:
        raise SystemExit("docs check: broken relative links:\n  " + "\n  ".join(bad_links))
    if bad_macros:
        raise SystemExit("docs check: disallowed \\operatorname macro in: " + ", ".join(bad_macros))
    corrupted = check_corrupted_table_math(files)
    if corrupted:
        raise SystemExit("docs check: corrupted ±/table cells: " + ", ".join(corrupted))
    total, counts = check_tests_registry()
    listed_count = check_registry_names()
    check_personal_paths()
    version = check_versions()
    obsolete = check_obsolete_claims()
    if obsolete:
        raise SystemExit("docs check: obsolete claims found:\n  " + "\n  ".join(obsolete))
    print(
        f"docs check: ok ({len(files)} markdown files, {link_count} relative links, "
        f"{total} tests: {counts['unit']} unit / {counts['comprehensive']} comprehensive / "
        f"{counts['integration']} integration, version {version}"
        + (f", blood --list matched {listed_count}" if listed_count is not None else "")
        + ")"
    )


if __name__ == "__main__":
    main()
