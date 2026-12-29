/* Optimized ("peak") C baseline for the k-nearest-neighbours benchmark.
 * Same dataset, squared distances, tie rules and k = 5 as the exact-parity baseline,
 * but selects the k nearest neighbours with a bounded max-heap instead of sorting
 * every training point with qsort. Only the 600 query predictions are timed.
 * Default mode prints one key=value line; `--sweep` prints `k,accuracy,predicted_true`
 * for odd k from 1 to 29, not timed.
 * Portable C11: timespec_get works on Windows (UCRT), Linux and macOS.
 *
 * Build:
 *   clang -O3 -o results/tmp/k_nearest_neighbors_peak_c benchmarks/c/k_nearest_neighbors_peak.c
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    double x1;
    double x2;
    int label;
} Point;

typedef struct {
    double dist;
    uint64_t index;
    int label;
} Neighbor;

static unsigned long long now_ns(void) {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (unsigned long long)ts.tv_sec * 1000000000ULL + (unsigned long long)ts.tv_nsec;
}

static uint64_t hash32(uint64_t i) {
    uint64_t h0 = (i * 2654435761ULL + 1013904223ULL) % 4294967296ULL;
    uint64_t h1 = h0 ^ (h0 / 65536ULL);
    uint64_t h2 = (h1 * 1597334677ULL + 3812015801ULL) % 4294967296ULL;
    return h2 ^ (h2 / 8192ULL);
}

static void make_data(uint64_t start, size_t n, Point *out) {
    const double spread = 1.4;
    for (size_t k = 0; k < n; k++) {
        uint64_t i = start + (uint64_t)k;
        int label = (i % 2ULL == 0ULL);
        double u1 = (double)hash32(i) / 4294967296.0;
        double u2 = (double)hash32(i + 100003ULL) / 4294967296.0;
        double c = label ? 0.75 : -0.75;
        out[k].x1 = c + spread * (2.0 * u1 - 1.0);
        out[k].x2 = c + spread * (2.0 * u2 - 1.0);
        out[k].label = label;
    }
}

/* Neighbour a is closer than b, breaking distance ties by lower training index. */
static int closer(const Neighbor *a, const Neighbor *b) {
    if (a->dist < b->dist) {
        return 1;
    }
    if (a->dist > b->dist) {
        return 0;
    }
    return a->index < b->index;
}

/* Max-heap on closeness: the worst retained neighbour sits at heap[0]. */
static void heap_sift_up(Neighbor *heap, size_t pos) {
    while (pos > 0) {
        size_t parent = (pos - 1) / 2;
        if (!closer(&heap[parent], &heap[pos])) {
            break;
        }
        Neighbor tmp = heap[parent];
        heap[parent] = heap[pos];
        heap[pos] = tmp;
        pos = parent;
    }
}

static void heap_sift_down(Neighbor *heap, size_t k, size_t pos) {
    for (;;) {
        size_t left = 2 * pos + 1;
        if (left >= k) {
            return;
        }
        size_t right = left + 1;
        size_t worst = left;
        if (right < k && closer(&heap[left], &heap[right])) {
            worst = right;
        }
        if (!closer(&heap[pos], &heap[worst])) {
            return;
        }
        Neighbor tmp = heap[pos];
        heap[pos] = heap[worst];
        heap[worst] = tmp;
        pos = worst;
    }
}

/* Returns 1 for true, 0 for false. heap must hold at least k entries. */
static int predict_one(const Point *train, size_t train_n, const Point *query, size_t k, Neighbor *heap) {
    size_t size = 0;
    for (size_t i = 0; i < train_n; i++) {
        double dx = train[i].x1 - query->x1;
        double dy = train[i].x2 - query->x2;
        Neighbor candidate;
        candidate.dist = dx * dx + dy * dy;
        candidate.index = (uint64_t)i;
        candidate.label = train[i].label;
        if (size < k) {
            heap[size] = candidate;
            heap_sift_up(heap, size);
            size++;
        } else if (closer(&candidate, &heap[0])) {
            heap[0] = candidate;
            heap_sift_down(heap, k, 0);
        }
    }
    size_t votes_true = 0;
    size_t nearest = 0;
    for (size_t i = 0; i < k; i++) {
        if (heap[i].label) {
            votes_true++;
        }
        if (closer(&heap[i], &heap[nearest])) {
            nearest = i;
        }
    }
    size_t votes_false = k - votes_true;
    if (votes_true > votes_false) {
        return 1;
    }
    if (votes_false > votes_true) {
        return 0;
    }
    return heap[nearest].label;
}

static void print_sweep(const Point *train, size_t train_n, const Point *queries, size_t n_query, Neighbor *heap, int *preds) {
    for (size_t k = 1; k <= 29; k += 2) {
        for (size_t i = 0; i < n_query; i++) {
            preds[i] = predict_one(train, train_n, &queries[i], k, heap);
        }
        size_t predicted_true = 0;
        size_t correct = 0;
        for (size_t i = 0; i < n_query; i++) {
            if (preds[i]) {
                predicted_true++;
            }
            if ((preds[i] != 0) == (queries[i].label != 0)) {
                correct++;
            }
        }
        printf("%zu,%.17g,%zu\n", k, (double)correct / (double)n_query, predicted_true);
    }
}

int main(int argc, char **argv) {
    const size_t n_train = 2400;
    const size_t n_query = 600;
    const size_t k = 5;
    Point *train = (Point *)malloc(n_train * sizeof(Point));
    Point *queries = (Point *)malloc(n_query * sizeof(Point));
    /* 29 entries cover every odd k used by --sweep. */
    Neighbor *heap = (Neighbor *)malloc(29 * sizeof(Neighbor));
    int *preds = (int *)malloc(n_query * sizeof(int));
    if (train == NULL || queries == NULL || heap == NULL || preds == NULL) {
        free(train);
        free(queries);
        free(heap);
        free(preds);
        return 1;
    }
    make_data(0, n_train, train);
    make_data((uint64_t)n_train, n_query, queries);

    if (argc > 1 && strcmp(argv[1], "--sweep") == 0) {
        print_sweep(train, n_train, queries, n_query, heap, preds);
        free(train);
        free(queries);
        free(heap);
        free(preds);
        return 0;
    }

    unsigned long long t0 = now_ns();
    for (size_t i = 0; i < n_query; i++) {
        preds[i] = predict_one(train, n_train, &queries[i], k, heap);
    }
    unsigned long long t1 = now_ns();
    size_t predicted_true = 0;
    size_t correct = 0;
    for (size_t i = 0; i < n_query; i++) {
        if (preds[i]) {
            predicted_true++;
        }
        if ((preds[i] != 0) == (queries[i].label != 0)) {
            correct++;
        }
    }
    double accuracy = (double)correct / (double)n_query;
    printf("lang=c-peak n_train=%zu n_query=%zu k=%zu accuracy=%.17g predicted_true=%zu fit_ns=%llu\n",
           n_train, n_query, k, accuracy, predicted_true, t1 - t0);
    free(train);
    free(queries);
    free(heap);
    free(preds);
    return 0;
}
