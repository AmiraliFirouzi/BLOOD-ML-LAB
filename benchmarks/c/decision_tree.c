/* C baseline for the decision tree benchmark.
 * Same dataset, CART Gini criterion, exact rational split comparison, deterministic tie
 * rules, midpoint threshold fallback and tree limits as benchmarks/blood/decision_tree/main.blood.
 * Only the fit is timed. Default mode prints one key=value line; `--sweep` prints
 * `depth,train_accuracy,test_accuracy,nodes,leaves` for depths 1..10 (not timed).
 * Portable C11: timespec_get works on Windows (UCRT), Linux and macOS.
 *
 * Build:
 *   clang -O3 -o results/tmp/decision_tree_c benchmarks/c/decision_tree.c
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static unsigned long long now_ns(void) {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (unsigned long long)ts.tv_sec * 1000000000ULL + (unsigned long long)ts.tv_nsec;
}

typedef struct {
    double x[2];
    int label;
} Sample;

typedef struct Node {
    int is_leaf;
    int label;
    uint64_t samples;
    size_t feature;
    double threshold;
    struct Node *left;
    struct Node *right;
} Node;

typedef struct {
    Node *node;
    uint64_t nodes;
    uint64_t leaves;
    uint64_t depth;
} Built;

static void *xmalloc(size_t bytes) {
    void *p = malloc(bytes);
    if (!p) {
        fprintf(stderr, "out of memory\n");
        exit(1);
    }
    return p;
}

static uint64_t hash32(uint64_t i) {
    uint64_t h0 = (i * 2654435761ULL + 1013904223ULL) % 4294967296ULL;
    uint64_t h1 = h0 ^ (h0 / 65536ULL);
    uint64_t h2 = (h1 * 1597334677ULL + 3812015801ULL) % 4294967296ULL;
    return h2 ^ (h2 / 8192ULL);
}

static void make_points(uint64_t start, uint64_t n, Sample *out) {
    for (uint64_t k = 0; k < n; k++) {
        uint64_t i = start + k;
        double u1 = (double)hash32(i) / 4294967296.0;
        double u2 = (double)hash32(i + 100003ULL) / 4294967296.0;
        double x1 = 6.0 * u1 - 3.0;
        double x2 = 6.0 * u2 - 3.0;
        out[k].x[0] = x1;
        out[k].x[1] = x2;
        out[k].label = (x1 + x2 > 0.0) ? 1 : 0;
    }
}

/* Exact a/b < c/d for non-negative integers with b,d > 0. */
static int ratio_less(uint64_t a, uint64_t b, uint64_t c, uint64_t d) {
    for (;;) {
        uint64_t q1 = a / b;
        uint64_t q2 = c / d;
        if (q1 != q2) {
            return q1 < q2;
        }
        uint64_t r1 = a % b;
        uint64_t r2 = c % d;
        if (r1 == 0 || r2 == 0) {
            return r1 == 0 && r2 != 0;
        }
        uint64_t old_b = b;
        a = d;
        b = r2;
        c = old_b;
        d = r1;
    }
}

static const Sample *g_sort_data;
static size_t g_sort_feature;

static int compare_indices(const void *pa, const void *pb) {
    size_t ia = *(const size_t *)pa;
    size_t ib = *(const size_t *)pb;
    double va = g_sort_data[ia].x[g_sort_feature];
    double vb = g_sort_data[ib].x[g_sort_feature];
    if (va < vb) {
        return -1;
    }
    if (va > vb) {
        return 1;
    }
    return (ia > ib) - (ia < ib);
}

static Built leaf_node(int label, uint64_t samples) {
    Node *node = (Node *)xmalloc(sizeof(Node));
    node->is_leaf = 1;
    node->label = label;
    node->samples = samples;
    node->feature = 0;
    node->threshold = 0.0;
    node->left = NULL;
    node->right = NULL;
    Built out;
    out.node = node;
    out.nodes = 1;
    out.leaves = 1;
    out.depth = 1;
    return out;
}

static Built build_node(const Sample *data, const size_t *indices, size_t n,
                        size_t depth, size_t max_depth, size_t min_leaf) {
    uint64_t total_true = 0;
    for (size_t k = 0; k < n; k++) {
        if (data[indices[k]].label) {
            total_true++;
        }
    }
    uint64_t total_false = (uint64_t)n - total_true;
    int majority = total_true * 2 > (uint64_t)n;
    if (total_true == 0 || total_true == (uint64_t)n || depth >= max_depth ||
        n / 2 < min_leaf) {
        return leaf_node(majority, (uint64_t)n);
    }

    int best_found = 0;
    uint64_t best_num = 0;
    uint64_t best_den = 1;
    size_t best_feature = 0;
    double best_threshold = 0.0;

    for (size_t feature = 0; feature < 2; feature++) {
        size_t *order = (size_t *)xmalloc(n * sizeof(size_t));
        memcpy(order, indices, n * sizeof(size_t));
        g_sort_data = data;
        g_sort_feature = feature;
        qsort(order, n, sizeof(size_t), compare_indices);

        uint64_t t_left = 0;
        uint64_t f_left = 0;
        size_t pos = 0;
        while (pos < n) {
            double value = data[order[pos]].x[feature];
            size_t j = pos;
            while (j < n && data[order[j]].x[feature] == value) {
                if (data[order[j]].label) {
                    t_left++;
                } else {
                    f_left++;
                }
                j++;
            }
            if (j < n) {
                double next_value = data[order[j]].x[feature];
                uint64_t n_left = t_left + f_left;
                uint64_t n_right = (uint64_t)n - n_left;
                if (n_left >= min_leaf && n_right >= min_leaf) {
                    uint64_t t_right = total_true - t_left;
                    uint64_t f_right = total_false - f_left;
                    uint64_t num = t_left * f_left * n_right + t_right * f_right * n_left;
                    uint64_t den = n_left * n_right;
                    if (!best_found || ratio_less(num, den, best_num, best_den)) {
                        best_found = 1;
                        best_num = num;
                        best_den = den;
                        best_feature = feature;
                        double midpoint = 0.5 * value + 0.5 * next_value;
                        if (midpoint > value && midpoint < next_value) {
                            best_threshold = midpoint;
                        } else {
                            best_threshold = value;
                        }
                    }
                }
            }
            pos = j;
        }
        free(order);
    }

    if (!best_found) {
        return leaf_node(majority, (uint64_t)n);
    }

    size_t *left_indices = (size_t *)xmalloc(n * sizeof(size_t));
    size_t *right_indices = (size_t *)xmalloc(n * sizeof(size_t));
    size_t left_n = 0;
    size_t right_n = 0;
    for (size_t k = 0; k < n; k++) {
        if (data[indices[k]].x[best_feature] <= best_threshold) {
            left_indices[left_n++] = indices[k];
        } else {
            right_indices[right_n++] = indices[k];
        }
    }
    if (left_n == 0 || right_n == 0 || left_n == n) {
        free(left_indices);
        free(right_indices);
        return leaf_node(majority, (uint64_t)n);
    }

    Built left = build_node(data, left_indices, left_n, depth + 1, max_depth, min_leaf);
    Built right = build_node(data, right_indices, right_n, depth + 1, max_depth, min_leaf);
    free(left_indices);
    free(right_indices);

    Node *node = (Node *)xmalloc(sizeof(Node));
    node->is_leaf = 0;
    node->label = majority;
    node->samples = (uint64_t)n;
    node->feature = best_feature;
    node->threshold = best_threshold;
    node->left = left.node;
    node->right = right.node;

    Built out;
    out.node = node;
    out.nodes = 1 + left.nodes + right.nodes;
    out.leaves = left.leaves + right.leaves;
    out.depth = 1 + (left.depth > right.depth ? left.depth : right.depth);
    return out;
}

static void free_tree(Node *node) {
    if (!node) {
        return;
    }
    if (!node->is_leaf) {
        free_tree(node->left);
        free_tree(node->right);
    }
    free(node);
}

static Built fit_tree(const Sample *data, size_t n, size_t max_depth, size_t min_leaf) {
    size_t *indices = (size_t *)xmalloc(n * sizeof(size_t));
    for (size_t i = 0; i < n; i++) {
        indices[i] = i;
    }
    Built out = build_node(data, indices, n, 1, max_depth, min_leaf);
    free(indices);
    return out;
}

static int predict_node(const Node *node, const Sample *s) {
    while (!node->is_leaf) {
        if (s->x[node->feature] <= node->threshold) {
            node = node->left;
        } else {
            node = node->right;
        }
    }
    return node->label;
}

static double accuracy(const Node *root, const Sample *data, size_t n) {
    uint64_t correct = 0;
    for (size_t i = 0; i < n; i++) {
        if (predict_node(root, &data[i]) == data[i].label) {
            correct++;
        }
    }
    return (double)correct / (double)n;
}

int main(int argc, char **argv) {
    const size_t n_train = 10000;
    const size_t n_test = 2500;
    const size_t max_depth = 6;
    const size_t min_leaf = 5;
    Sample *train = (Sample *)xmalloc(n_train * sizeof(Sample));
    Sample *test = (Sample *)xmalloc(n_test * sizeof(Sample));
    make_points(0, n_train, train);
    make_points(n_train, n_test, test);

    if (argc > 1 && strcmp(argv[1], "--sweep") == 0) {
        for (size_t depth = 1; depth <= 10; depth++) {
            Built m = fit_tree(train, n_train, depth, min_leaf);
            double train_acc = accuracy(m.node, train, n_train);
            double test_acc = accuracy(m.node, test, n_test);
            printf("%zu,%.17g,%.17g,%llu,%llu\n", depth, train_acc, test_acc,
                   (unsigned long long)m.nodes, (unsigned long long)m.leaves);
            free_tree(m.node);
        }
        free(train);
        free(test);
        return 0;
    }

    unsigned long long t0 = now_ns();
    Built m = fit_tree(train, n_train, max_depth, min_leaf);
    unsigned long long t1 = now_ns();
    double train_acc = accuracy(m.node, train, n_train);
    double test_acc = accuracy(m.node, test, n_test);
    uint64_t predicted_true = 0;
    for (size_t i = 0; i < n_test; i++) {
        if (predict_node(m.node, &test[i])) {
            predicted_true++;
        }
    }
    size_t root_feature = m.node->is_leaf ? 99 : m.node->feature;
    double root_threshold = m.node->is_leaf ? 0.0 : m.node->threshold;
    printf("lang=c n_train=%zu n_test=%zu max_depth=%zu min_samples_leaf=%zu "
           "nodes=%llu leaves=%llu depth=%llu root_feature=%zu root_threshold=%.17g "
           "train_accuracy=%.17g test_accuracy=%.17g predicted_true=%llu fit_ns=%llu\n",
           n_train, n_test, max_depth, min_leaf, (unsigned long long)m.nodes,
           (unsigned long long)m.leaves, (unsigned long long)m.depth, root_feature,
           root_threshold, train_acc, test_acc, (unsigned long long)predicted_true,
           (unsigned long long)(t1 - t0));
    free_tree(m.node);
    free(train);
    free(test);
    return 0;
}
