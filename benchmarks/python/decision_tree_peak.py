"""Optimized ("peak") NumPy baseline for the decision tree benchmark.

Same dataset, CART Gini criterion, deterministic tie rules, midpoint threshold fallback
and tree limits as benchmarks/blood/decision_tree/main.blood. The exact-parity NumPy
baseline evaluates each candidate split in a Python loop with exact rationals; this
version computes every candidate threshold's Gini score in one NumPy array per feature,
selects the best threshold per feature, and compares the two feature winners with the
exact rational helper. Only the fit is timed.
Run: python benchmarks/python/decision_tree_peak.py
      python benchmarks/python/decision_tree_peak.py --sweep
"""

import sys
import time

import numpy as np

N_TRAIN = 10000
N_TEST = 2500
MAX_DEPTH = 6
MIN_LEAF = 5
DEPTH_MAX = 10


def hash32(ii):
    h0 = (ii * np.int64(2654435761) + np.int64(1013904223)) % np.int64(4294967296)
    h1 = h0 ^ (h0 // np.int64(65536))
    h2 = (h1 * np.int64(1597334677) + np.int64(3812015801)) % np.int64(4294967296)
    return h2 ^ (h2 // np.int64(8192))


def make_points(start, n):
    ii = np.arange(start, start + n, dtype=np.int64)
    u1 = hash32(ii).astype(np.float64) / 4294967296.0
    u2 = hash32(ii + np.int64(100003)).astype(np.float64) / 4294967296.0
    x1 = 6.0 * u1 - 3.0
    x2 = 6.0 * u2 - 3.0
    label = (x1 + x2) > 0.0
    return np.column_stack((x1, x2)), label


def ratio_less(a, b, c, d):
    """Exact a/b < c/d for non-negative Python integers with b, d > 0."""
    while True:
        q1, r1 = divmod(a, b)
        q2, r2 = divmod(c, d)
        if q1 != q2:
            return q1 < q2
        if r1 == 0 or r2 == 0:
            return r1 == 0 and r2 != 0
        a, b, c, d = d, r2, b, r1


def build_node(x, labels, indices, depth, max_depth, min_leaf):
    n = len(indices)
    node_labels = labels[indices]
    total_true = int(node_labels.sum())
    total_false = n - total_true
    majority = total_true * 2 > n
    if (
        total_true == 0
        or total_true == n
        or depth >= max_depth
        or n // 2 < min_leaf
    ):
        return {"leaf": True, "label": majority, "samples": n}, 1, 1, 1

    best = None
    for feature in (0, 1):
        vals = x[indices, feature]
        order = np.lexsort((indices, vals))
        sorted_vals = vals[order]
        sorted_labels = labels[indices[order]]
        ends = np.flatnonzero(sorted_vals[1:] != sorted_vals[:-1]) + 1
        if ends.size == 0:
            continue
        j = ends.astype(np.int64)
        keep = (j >= min_leaf) & ((n - j) >= min_leaf)
        j = j[keep]
        if j.size == 0:
            continue
        cum_true = np.cumsum(sorted_labels, dtype=np.int64)
        n_left = j
        n_right = n - n_left
        t_left = cum_true[j - 1]
        f_left = n_left - t_left
        t_right = total_true - t_left
        f_right = total_false - f_left
        num = t_left * f_left * n_right + t_right * f_right * n_left
        den = n_left * n_right
        score = num.astype(np.float64) / den.astype(np.float64)
        pick = int(np.argmin(score))
        jj = int(j[pick])
        cand_num = int(num[pick])
        cand_den = int(den[pick])
        value = float(sorted_vals[jj - 1])
        next_value = float(sorted_vals[jj])
        midpoint = 0.5 * value + 0.5 * next_value
        if value < midpoint < next_value:
            threshold = midpoint
        else:
            threshold = value
        if best is None or ratio_less(cand_num, cand_den, best[0], best[1]):
            best = (cand_num, cand_den, feature, threshold)

    if best is None:
        return {"leaf": True, "label": majority, "samples": n}, 1, 1, 1

    _, _, feature, threshold = best
    values = x[indices, feature]
    left_mask = values <= threshold
    left_indices = indices[left_mask]
    right_indices = indices[~left_mask]
    if len(left_indices) == 0 or len(right_indices) == 0 or len(left_indices) == n:
        return {"leaf": True, "label": majority, "samples": n}, 1, 1, 1

    left, ln, ll, ld = build_node(
        x, labels, left_indices, depth + 1, max_depth, min_leaf
    )
    right, rn, rl, rd = build_node(
        x, labels, right_indices, depth + 1, max_depth, min_leaf
    )
    node = {
        "leaf": False,
        "label": majority,
        "samples": n,
        "feature": feature,
        "threshold": threshold,
        "left": left,
        "right": right,
    }
    return node, 1 + ln + rn, ll + rl, 1 + max(ld, rd)


def fit_tree(x, labels, max_depth, min_leaf):
    indices = np.arange(len(labels), dtype=np.int64)
    root, nodes, leaves, depth = build_node(
        x, labels, indices, 1, max_depth, min_leaf
    )
    return {"root": root, "nodes": nodes, "leaves": leaves, "depth": depth}


def predict(node, x1, x2):
    while not node["leaf"]:
        value = x1 if node["feature"] == 0 else x2
        if value <= node["threshold"]:
            node = node["left"]
        else:
            node = node["right"]
    return node["label"]


def accuracy(model, x, labels):
    root = model["root"]
    correct = 0
    for i in range(len(labels)):
        if predict(root, float(x[i, 0]), float(x[i, 1])) == bool(labels[i]):
            correct += 1
    return correct / len(labels)


def main():
    train_x, train_y = make_points(0, N_TRAIN)
    test_x, test_y = make_points(N_TRAIN, N_TEST)
    if len(sys.argv) > 1 and sys.argv[1] == "--sweep":
        for depth in range(1, DEPTH_MAX + 1):
            m = fit_tree(train_x, train_y, depth, MIN_LEAF)
            print(
                f"{depth},{accuracy(m, train_x, train_y)!r},"
                f"{accuracy(m, test_x, test_y)!r},{m['nodes']},{m['leaves']}"
            )
        return

    t0 = time.perf_counter_ns()
    m = fit_tree(train_x, train_y, MAX_DEPTH, MIN_LEAF)
    t1 = time.perf_counter_ns()
    train_acc = accuracy(m, train_x, train_y)
    test_acc = accuracy(m, test_x, test_y)
    root = m["root"]
    root_feature = 99 if root["leaf"] else root["feature"]
    root_threshold = 0.0 if root["leaf"] else root["threshold"]
    predicted_true = sum(
        1
        for i in range(N_TEST)
        if predict(root, float(test_x[i, 0]), float(test_x[i, 1]))
    )
    print(
        f"lang=numpy-peak n_train={N_TRAIN} n_test={N_TEST} max_depth={MAX_DEPTH} "
        f"min_samples_leaf={MIN_LEAF} nodes={m['nodes']} leaves={m['leaves']} "
        f"depth={m['depth']} root_feature={root_feature} "
        f"root_threshold={root_threshold!r} train_accuracy={train_acc!r} "
        f"test_accuracy={test_acc!r} predicted_true={predicted_true} fit_ns={t1 - t0}"
    )


if __name__ == "__main__":
    main()
