/* C baseline for the k-medoids benchmark.
 * Same dataset, Euclidean pairwise distances, PAM BUILD initialization, SWAP loop,
 * and tie rules as benchmarks/blood/k_medoids/main.blood. Only the fit is timed.
 * Default mode prints one key=value line; `--history` prints `iteration,inertia` (not timed).
 * Portable C11: timespec_get works on Windows (UCRT), Linux and macOS.
 *
 * Build:
 *   clang -O3 -o results/tmp/k_medoids_c benchmarks/c/k_medoids.c -lm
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

static uint64_t hash32(uint64_t i) {
    uint64_t h0 = (i * 2654435761ULL + 1013904223ULL) % 4294967296ULL;
    uint64_t h1 = h0 ^ (h0 / 65536ULL);
    uint64_t h2 = (h1 * 1597334677ULL + 3812015801ULL) % 4294967296ULL;
    return h2 ^ (h2 / 8192ULL);
}

static void make_data(size_t n, double *data) {
    const double spread = 3.5;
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

typedef struct {
    size_t n;
    size_t dims;
    size_t k;
    uint64_t iterations;
    double inertia;
    uint64_t *medoid_indices;
    double *medoids;
    double *history;
} Model;

static double assign_from_dist(
    const double *dist,
    size_t n,
    const uint64_t *medoids,
    size_t k,
    uint64_t *labels,
    double *d1,
    double *d2
) {
    double inertia = 0.0;
    for (size_t i = 0; i < n; i++) {
        uint64_t best = 0;
        double best_d = dist[i * n + medoids[0]];
        double second_d = INFINITY;
        const double *row = dist + i * n;
        for (size_t c = 1; c < k; c++) {
            double d = row[medoids[c]];
            if (d < best_d) {
                second_d = best_d;
                best_d = d;
                best = (uint64_t)c;
            } else if (d < second_d) {
                second_d = d;
            }
        }
        labels[i] = best;
        d1[i] = best_d;
        d2[i] = second_d;
        inertia += best_d;
    }
    return inertia;
}

__attribute__((noinline))
static int fit_kmedoids(const double *data, size_t n, size_t dims, size_t k,
                        uint64_t max_iter, Model *out) {
    double *dist = (double *)calloc(n * n, sizeof(double));
    uint64_t *medoids = (uint64_t *)malloc(k * sizeof(uint64_t));
    uint64_t *labels = (uint64_t *)malloc(n * sizeof(uint64_t));
    double *d1 = (double *)malloc(n * sizeof(double));
    double *d2 = (double *)malloc(n * sizeof(double));
    double *nearest = (double *)malloc(n * sizeof(double));
    double *medoid_coords = (double *)malloc(k * dims * sizeof(double));
    double *history = (double *)malloc((size_t)max_iter * sizeof(double));
    unsigned char *chosen = (unsigned char *)calloc(n, 1);
    unsigned char *is_medoid = (unsigned char *)calloc(n, 1);
    if (!dist || !medoids || !labels || !d1 || !d2 || !nearest ||
        !medoid_coords || !history || !chosen || !is_medoid) {
        free(dist); free(medoids); free(labels); free(d1); free(d2);
        free(nearest); free(medoid_coords); free(history); free(chosen); free(is_medoid);
        return 1;
    }

    for (size_t i = 0; i < n; i++) {
        for (size_t j = i + 1; j < n; j++) {
            double s = 0.0;
            for (size_t d = 0; d < dims; d++) {
                double diff = data[i * dims + d] - data[j * dims + d];
                s += diff * diff;
            }
            double r = sqrt(s);
            dist[i * n + j] = r;
            dist[j * n + i] = r;
        }
    }

    /* PAM BUILD initialization */
    size_t first = 0;
    double first_sum = 0.0;
    for (size_t i = 0; i < n; i++) {
        double s = 0.0;
        const double *row = dist + i * n;
        for (size_t j = 0; j < n; j++) {
            s += row[j];
        }
        if (i == 0 || s < first_sum) {
            first = i;
            first_sum = s;
        }
    }
    chosen[first] = 1;
    medoids[0] = (uint64_t)first;
    is_medoid[first] = 1;
    for (size_t j = 0; j < n; j++) {
        nearest[j] = dist[first * n + j];
    }

    for (size_t m = 1; m < k; m++) {
        size_t best_h = n;
        double best_gain = 0.0;
        for (size_t h = 0; h < n; h++) {
            if (!chosen[h]) {
                double gain = 0.0;
                const double *row = dist + h * n;
                for (size_t j = 0; j < n; j++) {
                    double diff = nearest[j] - row[j];
                    if (diff > 0.0) {
                        gain += diff;
                    }
                }
                if (best_h == n || gain > best_gain) {
                    best_h = h;
                    best_gain = gain;
                }
            }
        }
        chosen[best_h] = 1;
        medoids[m] = (uint64_t)best_h;
        is_medoid[best_h] = 1;
        for (size_t j = 0; j < n; j++) {
            double d = dist[best_h * n + j];
            if (d < nearest[j]) {
                nearest[j] = d;
            }
        }
    }

    /* PAM SWAP optimization */
    double inertia = assign_from_dist(dist, n, medoids, k, labels, d1, d2);
    uint64_t iterations = 0;
    for (uint64_t iter = 1; iter <= max_iter; iter++) {
        double best_delta = 0.0;
        size_t best_m = k;
        size_t best_h = n;
        for (size_t m = 0; m < k; m++) {
            for (size_t h = 0; h < n; h++) {
                if (!is_medoid[h]) {
                    double delta = 0.0;
                    for (size_t i = 0; i < n; i++) {
                        double dh = dist[i * n + h];
                        if (labels[i] == (uint64_t)m) {
                            double new_d = (k == 1) ? dh : (dh < d2[i] ? dh : d2[i]);
                            delta += new_d - d1[i];
                        } else if (dh < d1[i]) {
                            delta += dh - d1[i];
                        }
                    }
                    if (delta < best_delta) {
                        best_delta = delta;
                        best_m = m;
                        best_h = h;
                    }
                }
            }
        }
        if (best_delta < -1e-12 && best_m < k && best_h < n) {
            is_medoid[medoids[best_m]] = 0;
            medoids[best_m] = (uint64_t)best_h;
            is_medoid[best_h] = 1;
            inertia = assign_from_dist(dist, n, medoids, k, labels, d1, d2);
            history[iter - 1] = inertia;
            iterations = iter;
        } else {
            history[iter - 1] = inertia;
            iterations = iter;
            break;
        }
    }

    for (size_t m = 0; m < k; m++) {
        size_t idx = (size_t)medoids[m];
        for (size_t d = 0; d < dims; d++) {
            medoid_coords[m * dims + d] = data[idx * dims + d];
        }
    }

    free(dist); free(labels); free(d1); free(d2); free(nearest); free(chosen); free(is_medoid);
    out->n = n;
    out->dims = dims;
    out->k = k;
    out->iterations = iterations;
    out->inertia = inertia;
    out->medoid_indices = medoids;
    out->medoids = medoid_coords;
    out->history = history;
    return 0;
}

static void free_model(Model *m) {
    free(m->medoid_indices);
    free(m->medoids);
    free(m->history);
}

int main(int argc, char **argv) {
    const size_t N = 600;
    const size_t DIMS = 2;
    const size_t K = 6;
    const uint64_t MAX_ITER = 50;

    double *data = (double *)malloc(N * DIMS * sizeof(double));
    if (!data) return 1;
    make_data(N, data);

    /* Hide runtime shapes from constant propagation so C matches Blood's runtime API. */
    volatile size_t vn = N;
    volatile size_t vd = DIMS;
    volatile size_t vk = K;
    volatile uint64_t vmax = MAX_ITER;

    Model model = {0};
    if (argc > 1 && strcmp(argv[1], "--history") == 0) {
        if (fit_kmedoids(data, vn, vd, vk, vmax, &model) != 0) {
            free(data);
            return 1;
        }
        for (uint64_t t = 0; t < model.iterations; t++) {
            printf("%llu,%.17g\n", (unsigned long long)(t + 1), model.history[t]);
        }
    } else {
        unsigned long long t0 = now_ns();
        if (fit_kmedoids(data, vn, vd, vk, vmax, &model) != 0) {
            free(data);
            return 1;
        }
        unsigned long long t1 = now_ns();
        const uint64_t *mi = model.medoid_indices;
        const double *c = model.medoids;
        printf(
            "lang=c n=%zu dims=%zu k=%zu iterations=%llu inertia=%.17g "
            "m0=%llu m1=%llu m2=%llu m3=%llu m4=%llu m5=%llu "
            "c0=%.17g c1=%.17g c2=%.17g c3=%.17g c4=%.17g c5=%.17g "
            "c6=%.17g c7=%.17g c8=%.17g c9=%.17g c10=%.17g c11=%.17g fit_ns=%llu\n",
            N, DIMS, K, (unsigned long long)model.iterations, model.inertia,
            (unsigned long long)mi[0], (unsigned long long)mi[1], (unsigned long long)mi[2],
            (unsigned long long)mi[3], (unsigned long long)mi[4], (unsigned long long)mi[5],
            c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], c[9], c[10], c[11],
            t1 - t0
        );
    }

    free_model(&model);
    free(data);
    return 0;
}
