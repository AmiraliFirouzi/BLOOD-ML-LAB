/* C baseline for the k-means benchmark.
 * Same dataset, SplitMix64 seeded k-means++ initialization, Lloyd iterations, tie rules and
 * empty-cluster recovery as benchmarks/blood/k_means/main.blood. Only the fit is timed.
 * Default mode prints one key=value line; `--history` prints `iteration,inertia` (not timed).
 * Portable C11: timespec_get works on Windows (UCRT), Linux and macOS.
 *
 * Build:
 *   clang -O3 -o results/tmp/k_means_c benchmarks/c/k_means.c
 */
#include <math.h>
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

/* ---- SplitMix64, matching std.rand.seeded ---- */
typedef struct {
    uint64_t state;
} Rng;

static uint64_t mix64(uint64_t z) {
    uint64_t z1 = (z ^ (z >> 30)) * 13787848793156543929ULL;
    uint64_t z2 = (z1 ^ (z1 >> 27)) * 10723151780598845931ULL;
    return z2 ^ (z2 >> 31);
}

static uint64_t rng_next(Rng *r) {
    r->state += 11400714819323198485ULL;
    return mix64(r->state);
}

static uint64_t rng_below(Rng *r, uint64_t n) {
    uint64_t skip = (0ULL - n) % n;
    uint64_t x;
    do {
        x = rng_next(r);
    } while (x < skip);
    return x % n;
}

static double rng_unit(Rng *r) {
    return (double)(rng_next(r) >> 11) * 0.00000000000000011102230246251565;
}

/* ---- data ---- */
static uint64_t hash32(uint64_t i) {
    uint64_t h0 = (i * 2654435761ULL + 1013904223ULL) % 4294967296ULL;
    uint64_t h1 = h0 ^ (h0 / 65536ULL);
    uint64_t h2 = (h1 * 1597334677ULL + 3812015801ULL) % 4294967296ULL;
    return h2 ^ (h2 / 8192ULL);
}

static void make_data(size_t n, double *data) {
    const double spread = 4.0;
    for (size_t i = 0; i < n; i++) {
        uint64_t c = (uint64_t)i % 6ULL;
        double cx = (double)(c % 3ULL) * 8.0;
        double cy = (double)(c / 3ULL) * 8.0;
        double u1 = (double)hash32((uint64_t)i) / 4294967296.0;
        double u2 = (double)hash32((uint64_t)i + 100003ULL) / 4294967296.0;
        data[i * 2] = cx + spread * (2.0 * u1 - 1.0);
        data[i * 2 + 1] = cy + spread * (2.0 * u2 - 1.0);
    }
}

static double row_d2(const double *data, size_t i, const double *centroids, size_t c, size_t dims) {
    double d = 0.0;
    for (size_t j = 0; j < dims; j++) {
        double diff = data[i * dims + j] - centroids[c * dims + j];
        d += diff * diff;
    }
#ifdef KMEANS_FINITE_CHECK
    if (!isfinite(d)) {
        fprintf(stderr, "non-finite k-means distance\n");
        exit(1);
    }
#endif
    return d;
}

typedef struct {
    size_t n;
    size_t dims;
    size_t k;
    uint64_t iterations;
    double inertia;
    double *centroids;
    uint64_t *labels;
    uint64_t *counts;
    double *history;
} Model;

__attribute__((noinline))
static int fit_kmeans(const double *data, size_t n, size_t dims, size_t k,
                      uint64_t max_iter, uint64_t seed, Model *out) {
    const size_t cd = k * dims;
    double *centroids = (double *)malloc(cd * sizeof(double));
    uint64_t *labels = (uint64_t *)malloc(n * sizeof(uint64_t));
    uint64_t *new_labels = (uint64_t *)malloc(n * sizeof(uint64_t));
    uint64_t *counts = (uint64_t *)malloc(k * sizeof(uint64_t));
    uint64_t *new_counts = (uint64_t *)malloc(k * sizeof(uint64_t));
    double *distances = (double *)malloc(n * sizeof(double));
    double *nearest = (double *)malloc(n * sizeof(double));
    double *sums = (double *)malloc(cd * sizeof(double));
    double *new_centroids = (double *)malloc(cd * sizeof(double));
    double *history = (double *)malloc((size_t)max_iter * sizeof(double));
    unsigned char *chosen = (unsigned char *)calloc(n, 1);
    if (!centroids || !labels || !new_labels || !counts || !new_counts || !distances ||
        !nearest || !sums || !new_centroids || !history || !chosen) {
        free(centroids); free(labels); free(new_labels); free(counts); free(new_counts);
        free(distances); free(nearest); free(sums); free(new_centroids); free(history); free(chosen);
        return 1;
    }

    Rng rng;
    rng.state = seed;
    uint64_t first = rng_below(&rng, (uint64_t)n);
    chosen[first] = 1;
    for (size_t j = 0; j < dims; j++) {
        centroids[j] = data[(size_t)first * dims + j];
    }
    size_t placed = 1;
    while (placed < k) {
        double total = 0.0;
        for (size_t i = 0; i < n; i++) {
            double best = row_d2(data, i, centroids, 0, dims);
            for (size_t c = 1; c < placed; c++) {
                double d = row_d2(data, i, centroids, c, dims);
                if (d < best) {
                    best = d;
                }
            }
            nearest[i] = best;
            total += best;
        }
        size_t pick = n;
        if (total > 0.0) {
            double rem = rng_unit(&rng) * total;
            for (size_t i = 0; i < n; i++) {
                if (rem < nearest[i]) {
                    pick = i;
                    break;
                }
                rem -= nearest[i];
            }
            if (pick == n) {
                for (size_t i = 0; i < n; i++) {
                    if (nearest[i] > 0.0) {
                        pick = i;
                    }
                }
            }
        }
        if (pick == n) {
            for (size_t i = 0; i < n; i++) {
                if (!chosen[i]) {
                    pick = i;
                    break;
                }
            }
        }
        if (pick == n) {
            free(centroids); free(labels); free(new_labels); free(counts); free(new_counts);
            free(distances); free(nearest); free(sums); free(new_centroids); free(history); free(chosen);
            return 1;
        }
        chosen[pick] = 1;
        for (size_t j = 0; j < dims; j++) {
            centroids[placed * dims + j] = data[pick * dims + j];
        }
        placed++;
    }

    memset(labels, 0, n * sizeof(uint64_t));
    memset(counts, 0, k * sizeof(uint64_t));
    int has_prev = 0;
    uint64_t iterations = 0;
    double final_inertia = 0.0;

    for (uint64_t iter = 1; iter <= max_iter; iter++) {
        for (size_t i = 0; i < n; i++) {
            size_t best = 0;
            double best_d = row_d2(data, i, centroids, 0, dims);
            for (size_t c = 1; c < k; c++) {
                double d = row_d2(data, i, centroids, c, dims);
                if (d < best_d) {
                    best_d = d;
                    best = c;
                }
            }
            new_labels[i] = (uint64_t)best;
            distances[i] = best_d;
        }
        memset(new_counts, 0, k * sizeof(uint64_t));
        for (size_t i = 0; i < n; i++) {
            new_counts[new_labels[i]]++;
        }
        for (size_t e = 0; e < k; e++) {
            if (new_counts[e] == 0) {
                size_t pick = n;
                double pick_d = 0.0;
                for (size_t i = 0; i < n; i++) {
                    if (new_counts[new_labels[i]] > 1) {
                        if (pick == n || distances[i] > pick_d) {
                            pick = i;
                            pick_d = distances[i];
                        }
                    }
                }
                if (pick == n) {
                    free(centroids); free(labels); free(new_labels); free(counts); free(new_counts);
                    free(distances); free(nearest); free(sums); free(new_centroids); free(history); free(chosen);
                    return 1;
                }
                uint64_t old = new_labels[pick];
                new_counts[old]--;
                new_labels[pick] = (uint64_t)e;
                new_counts[e] = 1;
            }
        }
        memset(sums, 0, cd * sizeof(double));
        memset(counts, 0, k * sizeof(uint64_t));
        for (size_t i = 0; i < n; i++) {
            size_t lab = (size_t)new_labels[i];
            counts[lab]++;
            for (size_t j = 0; j < dims; j++) {
                sums[lab * dims + j] += data[i * dims + j];
            }
        }
        for (size_t c = 0; c < k; c++) {
            double cnt = (double)counts[c];
            for (size_t j = 0; j < dims; j++) {
                new_centroids[c * dims + j] = sums[c * dims + j] / cnt;
            }
        }
        double inertia_sum = 0.0;
        for (size_t i = 0; i < n; i++) {
            inertia_sum += row_d2(data, i, new_centroids, (size_t)new_labels[i], dims);
        }
        history[iter - 1] = inertia_sum;
        int same = has_prev;
        if (has_prev) {
            for (size_t i = 0; i < n; i++) {
                if (new_labels[i] != labels[i]) {
                    same = 0;
                    break;
                }
            }
        }
        memcpy(labels, new_labels, n * sizeof(uint64_t));
        memcpy(centroids, new_centroids, cd * sizeof(double));
        iterations = iter;
        final_inertia = inertia_sum;
        if (same && has_prev) {
            break;
        }
        has_prev = 1;
    }

    free(new_labels); free(new_counts); free(distances); free(nearest);
    free(sums); free(new_centroids); free(chosen);
    out->n = n;
    out->dims = dims;
    out->k = k;
    out->iterations = iterations;
    out->inertia = final_inertia;
    out->centroids = centroids;
    out->labels = labels;
    out->counts = counts;
    out->history = history;
    return 0;
}

static void free_model(Model *m) {
    free(m->centroids);
    free(m->labels);
    free(m->counts);
    free(m->history);
}

int main(int argc, char **argv) {
    volatile size_t n_v = 12000;
    volatile size_t dims_v = 2;
    volatile size_t k_v = 6;
    volatile uint64_t max_iter_v = 50;
    volatile uint64_t seed_v = 7;
    const size_t n = n_v;
    const size_t dims = dims_v;
    const size_t k = k_v;
    const uint64_t max_iter = max_iter_v;
    const uint64_t seed = seed_v;
    double *data = (double *)malloc(n * dims * sizeof(double));
    if (!data) {
        return 1;
    }
    make_data(n, data);
    int history_mode = argc > 1 && strcmp(argv[1], "--history") == 0;

    if (history_mode) {
        Model m;
        if (fit_kmeans(data, n, dims, k, max_iter, seed, &m) != 0) {
            free(data);
            return 1;
        }
        for (uint64_t t = 0; t < m.iterations; t++) {
            printf("%llu,%.17g\n", (unsigned long long)(t + 1), m.history[t]);
        }
        free_model(&m);
        free(data);
        return 0;
    }

    unsigned long long t0 = now_ns();
    Model m;
    int status = fit_kmeans(data, n, dims, k, max_iter, seed, &m);
    unsigned long long t1 = now_ns();
    if (status != 0) {
        free(data);
        return 1;
    }
    printf("lang=c n=%zu dims=%zu k=%zu seed=%llu iterations=%llu inertia=%.17g",
           n, dims, k, (unsigned long long)seed, (unsigned long long)m.iterations, m.inertia);
    for (size_t i = 0; i < k * dims; i++) {
        printf(" c%zu=%.17g", i, m.centroids[i]);
    }
    printf(" fit_ns=%llu\n", (unsigned long long)(t1 - t0));
    free_model(&m);
    free(data);
    return 0;
}
