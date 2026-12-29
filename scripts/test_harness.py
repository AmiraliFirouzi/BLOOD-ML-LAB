"""Self-tests for the benchmark parity harness.

Run: python scripts/test_harness.py
"""

import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import compare
import prepare_chart_data


def expect_failure(error_type, fn):
    try:
        fn()
    except error_type:
        return
    raise AssertionError(f"expected {error_type.__name__} from {fn}")


def main():
    kv = compare.parse_kv("lang=blood n=1000 w=1.5 predicted_true=201")
    assert kv["lang"] == "blood"
    assert kv["n"] == 1000 and isinstance(kv["n"], int)
    assert kv["predicted_true"] == 201 and isinstance(kv["predicted_true"], int)
    assert kv["w"] == 1.5

    for bad in ("x=nan", "x=NaN", "x=inf", "x=-inf", "x=Infinity"):
        expect_failure(RuntimeError, lambda bad=bad: compare.parse_kv(bad))

    assert compare.values_agree([1.0, 1.0 + 1e-13])
    assert not compare.values_agree([1.0, 1.0 + 1e-9])
    assert compare.values_agree([100000.0, 100000.0 + 5e-8])
    assert compare.values_agree([201, 201, 201])
    assert not compare.values_agree([201, 202])
    assert not compare.values_agree([float("nan"), float("nan")])
    assert not compare.values_agree([1.0, float("inf")])
    assert not compare.values_agree([1.0, math.nan])

    expect_failure(SystemExit, lambda: prepare_chart_data.parse_number("nan", "test"))
    expect_failure(SystemExit, lambda: prepare_chart_data.parse_number("inf", "test"))
    print("harness self-test: ok")


if __name__ == "__main__":
    main()
