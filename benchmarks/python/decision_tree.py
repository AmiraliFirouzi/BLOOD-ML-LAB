"""Pure-Python baseline for the decision tree benchmark.

Same dataset, CART Gini criterion, exact rational split comparison, deterministic tie
rules, midpoint threshold fallback and tree limits as benchmarks/blood/decision_tree/main.blood.
Only the fit is timed.
Run: python benchmarks/python/decision_tree.py
     python benchmarks/python/decision_tree.py --sweep
"""

import sys
import time

N_TRAIN = 10000
N_TEST = 2500
MAX_DEPTH = 6
MIN_LEAF = 5
DEPTH_MAX = 10


def hash32(i):
    h0 = (i * 2654435761 + 1013904223) % 4294967296
    h1 = h0 ^ (h0 // 65536)
    h2 = (h1 * 1597334677 + 3812015801) % 4294967296
    return h2 ^ (h2 // 8192)


def make_points(start, n):
    points = []
    for k in range(n):
        i = start + k
        u1 = hash32(i) / 4294967296.0
        u2 = hash32(i + 100003) / 4294967296.0
        x1 = 6.0 * u1 - 3.0
        x2 = 6.0 * u2 - 3.0
        points.append((x1, x2, x1 + x2 > 0.0))
    return points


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


def build_node(data, indices, depth, max_depth, min_leaf):
    n = len(indices)
    total_true = sum(1 for i in indices if data[i][2])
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
        order = sorted(indices, key=lambda idx: (data[idx][feature], idx))
        t_left = 0
        f_left = 0
        pos = 0
        while pos < n:
            value = data[order[pos]][feature]
            j = pos
            while j < n and data[order[j]][feature] == value:
                if data[order[j]][2]:
                    t_left += 1
                else:
                    f_left += 1
                j += 1
            if j < n:
                next_value = data[order[j]][feature]
                n_left = t_left + f_left
                n_right = n - n_left
                if n_left >= min_leaf and n_right >= min_leaf:
                    t_right = total_true - t_left
                    f_right = total_false - f_left
                    num = t_left * f_left * n_right + t_right * f_right * n_left
                    den = n_left * n_right
                    if best is None or ratio_less(num, den, best[0], best[1]):
                        midpoint = 0.5 * value + 0.5 * next_value
                        if value < midpoint < next_value:
                            threshold = midpoint
                        else:
                            threshold = value
                        best = (num, den, feature, threshold)
            pos = j
    if best is None:
        return {"leaf": True, "label": majority, "samples": n}, 1, 1, 1

    _, _, feature, threshold = best
    left_indices = []
    right_indices = []
    for idx in indices:
        if data[idx][feature] <= threshold:
            left_indices.append(idx)
        else:
            right_indices.append(idx)
    if not left_indices or not right_indices or len(left_indices) == n:
        return {"leaf": True, "label": majority, "samples": n}, 1, 1, 1

    left, ln, ll, ld = build_node(data, left_indices, depth + 1, max_depth, min_leaf)
    right, rn, rl, rd = build_node(data, right_indices, depth + 1, max_depth, min_leaf)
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


def fit_tree(data, max_depth, min_leaf):
    n = len(data)
    root, nodes, leaves, depth = build_node(data, list(range(n)), 1, max_depth, min_leaf)
    return {"root": root, "nodes": nodes, "leaves": leaves, "depth": depth}


def predict(node, sample):
    while not node["leaf"]:
        if sample[node["feature"]] <= node["threshold"]:
            node = node["left"]
        else:
            node = node["right"]
    return node["label"]


def accuracy(model, data):
    root = model["root"]
    return sum(1 for s in data if predict(root, s) == s[2]) / len(data)


def main():
    train = make_points(0, N_TRAIN)
    test = make_points(N_TRAIN, N_TEST)
    if len(sys.argv) > 1 and sys.argv[1] == "--sweep":
        for depth in range(1, DEPTH_MAX + 1):
            m = fit_tree(train, depth, MIN_LEAF)
            print(
                f"{depth},{accuracy(m, train)!r},{accuracy(m, test)!r},"
                f"{m['nodes']},{m['leaves']}"
            )
        return

    t0 = time.perf_counter_ns()
    m = fit_tree(train, MAX_DEPTH, MIN_LEAF)
    t1 = time.perf_counter_ns()
    train_acc = accuracy(m, train)
    test_acc = accuracy(m, test)
    root = m["root"]
    root_feature = 99 if root["leaf"] else root["feature"]
    root_threshold = 0.0 if root["leaf"] else root["threshold"]
    predicted_true = sum(1 for s in test if predict(root, s))
    print(
        f"lang=python n_train={N_TRAIN} n_test={N_TEST} max_depth={MAX_DEPTH} "
        f"min_samples_leaf={MIN_LEAF} nodes={m['nodes']} leaves={m['leaves']} "
        f"depth={m['depth']} root_feature={root_feature} "
        f"root_threshold={root_threshold!r} train_accuracy={train_acc!r} "
        f"test_accuracy={test_acc!r} predicted_true={predicted_true} fit_ns={t1 - t0}"
    )


if __name__ == "__main__":
    main()
