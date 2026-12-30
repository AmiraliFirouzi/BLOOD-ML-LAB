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

    stats = compare.dispersion_stats([1.0, 2.0, 3.0, 4.0, 5.0])
    assert stats["min_ms"] == 1.0 and stats["max_ms"] == 5.0
    assert stats["median_ms"] == 3.0 and abs(stats["mean_ms"] - 3.0) < 1e-15
    assert stats["q1_ms"] == 2.0 and stats["q3_ms"] == 4.0 and stats["iqr_ms"] == 2.0
    assert abs(stats["stdev_ms"] - 2.5 ** 0.5) < 1e-15
    assert stats["ci95_low_ms"] < stats["mean_ms"] < stats["ci95_high_ms"]
    assert stats["ci_method"] == "student_t_95" and stats["t_critical"] == compare.t_critical(4)
    single = compare.dispersion_stats([7.5])
    assert single["min_ms"] == single["max_ms"] == single["median_ms"] == 7.5
    assert single["iqr_ms"] == 0.0 and single["stdev_ms"] == 0.0

    assert abs(compare.t_critical(19) - 2.093024054) < 1e-9
    assert abs(compare.t_critical(2) - 4.302652730) < 1e-9
    twenty = compare.dispersion_stats([float(v) for v in range(1, 21)])
    expected_half = compare.t_critical(19) * twenty["stdev_ms"] / math.sqrt(20)
    assert abs((twenty["ci95_high_ms"] - twenty["mean_ms"]) - expected_half) < 1e-12

    orders_a = compare.interleaved_orders(["a", "b", "c", "d"], 10, 42)
    orders_b = compare.interleaved_orders(["a", "b", "c", "d"], 10, 42)
    assert orders_a == orders_b and len(orders_a) == 10
    assert all(sorted(order) == ["a", "b", "c", "d"] for order in orders_a)
    assert len({tuple(order) for order in orders_a}) > 1
    assert orders_a[0] != orders_a[1]

    ref = [1.0, 1.1, 0.9, 1.2, 0.8]
    other = [2.0, 2.2, 1.8, 2.4, 1.6]
    paired = compare.bootstrap_paired_stats(other, ref, 7, resamples=500)
    assert abs(paired["paired_ratio_median"] - 2.0) < 1e-12
    assert abs(paired["paired_diff_median_ms"] - 1.0) < 1e-12
    assert paired["paired_ratio_ci95_low"] <= paired["paired_ratio_median"] <= paired["paired_ratio_ci95_high"]
    assert paired == compare.bootstrap_paired_stats(other, ref, 7, resamples=500)

    assert compare.drift_pct([1.0, 1.0, 1.0, 2.0, 2.0, 2.0]) == 100.0
    assert compare.drift_pct([5.0, 5.0, 5.0, 5.0]) == 0.0

    # History/final parity uses the same combined tolerance as compare.py, including
    # large-magnitude inertia round-off, while non-finite values are rejected.
    assert compare.values_agree([127698.20244749759, 127698.20244749753])
    assert not compare.values_agree([127698.20244749759, math.nan])
    spec = {
        "implementations": [
            compare.impl("optional-rust", ["definitely-missing-binary"], "rust", optional=True),
            compare.impl("python", [sys.executable], "python"),
        ]
    }
    resolved, skipped = compare.resolve_implementations(spec)
    assert skipped == ["optional-rust"] and [r["label"] for r in resolved] == ["python"]

    expect_failure(SystemExit, lambda: prepare_chart_data.parse_number("nan", "test"))
    expect_failure(SystemExit, lambda: prepare_chart_data.parse_number("inf", "test"))
    print("harness self-test: ok")


if __name__ == "__main__":
    main()
