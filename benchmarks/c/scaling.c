/* C scaling study: k-NN, k-means, and PCA across input sizes.
 * Same generators and algorithms as benchmarks/blood/scaling/main.blood; only fit
 * time is printed via fit_ns. Portable C11, clang -O3.
 * Build:
 *   clang -O3 -o results/tmp/scaling_c benchmarks/c/scaling.c -lm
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

/* ---- k-NN (bounded max-heap partial selection, matching the peak C baseline) ---- */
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

static int closer(const Neighbor *a, const Neighbor *b) {
    if (a->dist < b->dist) {
        return 1;
    }
    if (a->dist > b->dist) {
        return 0;
    }
    return a->index < b->index;
}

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

static int predict_knn_one(const Point *train, size_t train_n, const Point *query, size_t k, Neighbor *heap) {
    size_t size = 0;
    for (size_t i = 0; i < train_n; i++) {
        double dx = train[i].x1 - query->x1;
        double dy = train[i].x2 - query->x2;
        Neighbor cand;
        cand.dist = dx * dx + dy * dy;
        cand.index = (uint64_t)i;
        cand.label = train[i].label;
        if (size < k) {
            heap[size] = cand;
            heap_sift_up(heap, size);
            size++;
        } else if (closer(&cand, &heap[0])) {
            heap[0] = cand;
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

static void make_knn_points(uint64_t start, size_t n, Point *out) {
    for (size_t k = 0; k < n; k++) {
        uint64_t i = start + (uint64_t)k;
        int label = (i % 2ULL == 0ULL);
        double u1 = (double)hash32(i) / 4294967296.0;
        double u2 = (double)hash32(i + 100003ULL) / 4294967296.0;
        double c = label ? 0.75 : -0.75;
        out[k].x1 = c + 1.4 * (2.0 * u1 - 1.0);
        out[k].x2 = c + 1.4 * (2.0 * u2 - 1.0);
        out[k].label = label;
    }
}

static void run_knn(void) {
    const size_t n_query = 200;
    const size_t n_train_sizes[] = {1000, 4000, 16000, 64000, 256000, 512000};
    Point *queries = (Point *)malloc(n_query * sizeof(Point));
    int *preds = (int *)malloc(n_query * sizeof(int));
    Neighbor heap[29];
    if (!queries || !preds) {
        free(queries);
        free(preds);
        return;
    }
    make_knn_points(9000000ULL, n_query, queries);
    for (size_t s = 0; s < sizeof(n_train_sizes) / sizeof(n_train_sizes[0]); s++) {
        size_t n = n_train_sizes[s];
        Point *train = (Point *)malloc(n * sizeof(Point));
        if (!train) {
            free(queries);
            free(preds);
            return;
        }
        make_knn_points(0, n, train);
        unsigned long long t0 = now_ns();
        for (size_t i = 0; i < n_query; i++) {
            preds[i] = predict_knn_one(train, n, &queries[i], 5, heap);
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
        printf("lang=c algo=knn n_train=%zu n_query=%zu k=5 accuracy=%.17g predicted_true=%zu fit_ns=%llu\n",
               n, n_query, (double)correct / (double)n_query, predicted_true, t1 - t0);
        free(train);
    }
    free(queries);
    free(preds);
}

/* ---- k-means (same Lloyd/k-means++ logic as the fixed-size C baseline) ---- */
typedef struct {
    uint64_t state;
} Rng;

static uint64_t rng_next(Rng *r) {
    r->state += 11400714819323198485ULL;
    uint64_t z = r->state;
    uint64_t z1 = (z ^ (z >> 30)) * 13787848793156543929ULL;
    uint64_t z2 = (z1 ^ (z1 >> 27)) * 10723151780598845931ULL;
    return z2 ^ (z2 >> 31);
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

static void make_kmeans_data(size_t n, double *data) {
    for (size_t i = 0; i < n; i++) {
        uint64_t c = (uint64_t)i % 6ULL;
        double cx = (double)(c % 3ULL) * 8.0;
        double cy = (double)(c / 3ULL) * 8.0;
        double u1 = (double)hash32((uint64_t)i) / 4294967296.0;
        double u2 = (double)hash32((uint64_t)i + 100003ULL) / 4294967296.0;
        data[i * 2] = cx + 4.0 * (2.0 * u1 - 1.0);
        data[i * 2 + 1] = cy + 4.0 * (2.0 * u2 - 1.0);
    }
}

static double row_d2(const double *data, size_t i, const double *centroids, size_t c, size_t dims) {
    double d = 0.0;
    for (size_t j = 0; j < dims; j++) {
        double diff = data[i * dims + j] - centroids[c * dims + j];
        d += diff * diff;
    }
    return d;
}

static int run_kmeans_one(const double *data, size_t n, uint64_t *iterations_out, double *inertia_out) {
    const size_t dims = 2;
    const size_t k = 6;
    const uint64_t max_iter = 50;
    double *centroids = (double *)malloc(k * dims * sizeof(double));
    double *new_centroids = (double *)malloc(k * dims * sizeof(double));
    double *sums = (double *)malloc(k * dims * sizeof(double));
    uint64_t *labels = (uint64_t *)calloc(n, sizeof(uint64_t));
    uint64_t *new_labels = (uint64_t *)malloc(n * sizeof(uint64_t));
    uint64_t *counts = (uint64_t *)malloc(k * sizeof(uint64_t));
    uint64_t *new_counts = (uint64_t *)malloc(k * sizeof(uint64_t));
    double *distances = (double *)malloc(n * sizeof(double));
    double *nearest = (double *)malloc(n * sizeof(double));
    unsigned char *chosen = (unsigned char *)calloc(n, 1);
    if (!centroids || !new_centroids || !sums || !labels || !new_labels ||
        !counts || !new_counts || !distances || !nearest || !chosen) {
        free(centroids); free(new_centroids); free(sums);
        free(labels); free(new_labels); free(counts); free(new_counts);
        free(distances); free(nearest); free(chosen);
        return 1;
    }
    Rng rng;
    rng.state = 7ULL;
    uint64_t first = rng_below(&rng, (uint64_t)n);
    chosen[first] = 1;
    centroids[0] = data[(size_t)first * dims];
    centroids[1] = data[(size_t)first * dims + 1];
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
            free(centroids); free(new_centroids); free(sums);
            free(labels); free(new_labels); free(counts); free(new_counts);
            free(distances); free(nearest); free(chosen);
            return 1;
        }
        chosen[pick] = 1;
        centroids[placed * dims] = data[pick * dims];
        centroids[placed * dims + 1] = data[pick * dims + 1];
        placed++;
    }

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
                    free(centroids); free(new_centroids); free(sums);
                    free(labels); free(new_labels); free(counts); free(new_counts);
                    free(distances); free(nearest); free(chosen);
                    return 1;
                }
                uint64_t old = new_labels[pick];
                new_counts[old]--;
                new_labels[pick] = (uint64_t)e;
                new_counts[e] = 1;
            }
        }
        memset(sums, 0, k * dims * sizeof(double));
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
        memcpy(centroids, new_centroids, k * dims * sizeof(double));
        iterations = iter;
        final_inertia = inertia_sum;
        if (same && has_prev) {
            break;
        }
        has_prev = 1;
    }
    *iterations_out = iterations;
    *inertia_out = final_inertia;
    free(centroids); free(new_centroids); free(sums);
    free(labels); free(new_labels); free(counts); free(new_counts);
    free(distances); free(nearest); free(chosen);
    return 0;
}

static void run_kmeans(void) {
    const size_t sizes[] = {12000, 48000, 192000, 768000, 3072000};
    const size_t dims = 2;
    for (size_t s = 0; s < sizeof(sizes) / sizeof(sizes[0]); s++) {
        size_t n = sizes[s];
        double *data = (double *)malloc(n * dims * sizeof(double));
        if (!data) {
            return;
        }
        make_kmeans_data(n, data);
        uint64_t iterations = 0;
        double inertia = 0.0;
        unsigned long long t0 = now_ns();
        int status = run_kmeans_one(data, n, &iterations, &inertia);
        unsigned long long t1 = now_ns();
        free(data);
        if (status != 0) {
            return;
        }
        printf("lang=c algo=kmeans n=%zu dims=2 k=6 iterations=%llu inertia=%.17g fit_ns=%llu\n",
               n, (unsigned long long)iterations, inertia, t1 - t0);
    }
}

/* ---- PCA (generic dims, same covariance/power iteration as the fixed-size baseline) ---- */
static void kahan_add(double *sum, double *c, double x) {
    double y = x - *c;
    double t = *sum + y;
    *c = (t - *sum) - y;
    *sum = t;
}

static void make_pca_data(uint64_t n, int dims, double *data) {
    double inv_sqrt = 1.0 / sqrt((double)dims);
    for (uint64_t i = 0; i < n; i++) {
        double z0 = 2.0 * ((double)hash32(i + 17ULL) / 4294967296.0) - 1.0;
        double z1 = 2.0 * ((double)hash32(i + 100020ULL) / 4294967296.0) - 1.0;
        for (int j = 0; j < dims; j++) {
            double e = 2.0 * ((double)hash32(i + (uint64_t)(j + 1) * 100003ULL + 37ULL) /
                              4294967296.0) - 1.0;
            double v = (j % 2 == 0) ? inv_sqrt : -inv_sqrt;
            data[i * (uint64_t)dims + (uint64_t)j] = 3.0 * inv_sqrt * z0 + 2.0 * v * z1 + 0.5 * e;
        }
    }
}

static int fit_pca_generic(const double *data, size_t n, int dims, int components,
                           uint64_t max_iter, double tol, uint64_t *iterations_out,
                           double *total_out, double *ratio0_out) {
    double *mean = (double *)calloc((size_t)dims, sizeof(double));
    double *mean_c = (double *)calloc((size_t)dims, sizeof(double));
    double *cov_sum = (double *)calloc((size_t)dims * (size_t)dims, sizeof(double));
    double *cov_comp = (double *)calloc((size_t)dims * (size_t)dims, sizeof(double));
    double *cov = (double *)calloc((size_t)dims * (size_t)dims, sizeof(double));
    double *residual = (double *)calloc((size_t)dims * (size_t)dims, sizeof(double));
    double *eigenvectors = (double *)calloc((size_t)dims * (size_t)dims, sizeof(double));
    double *v = (double *)calloc((size_t)dims, sizeof(double));
    double *w = (double *)calloc((size_t)dims, sizeof(double));
    double *next = (double *)calloc((size_t)dims, sizeof(double));
    double *ratios = (double *)calloc((size_t)components, sizeof(double));
    unsigned char *constant_col = (unsigned char *)calloc((size_t)dims, sizeof(unsigned char));
    if (!mean || !mean_c || !cov_sum || !cov_comp || !cov || !residual ||
        !eigenvectors || !v || !w || !next || !ratios || !constant_col) {
        free(mean); free(mean_c); free(cov_sum); free(cov_comp); free(cov);
        free(residual); free(eigenvectors); free(v); free(w); free(next); free(ratios);
        free(constant_col);
        return 1;
    }
    for (int j = 0; j < dims; j++) {
        double first = data[j];
        int same = 1;
        for (size_t i = 1; i < n; i++) {
            if (data[i * (size_t)dims + (size_t)j] != first) {
                same = 0;
                break;
            }
        }
        constant_col[j] = (unsigned char)same;
    }
    for (size_t i = 0; i < n; i++) {
        for (int j = 0; j < dims; j++) {
            kahan_add(&mean[j], &mean_c[j], data[i * (size_t)dims + (size_t)j]);
        }
    }
    double nf = (double)n;
    for (int j = 0; j < dims; j++) {
        mean[j] = constant_col[j] ? data[j] : mean[j] / nf;
    }
    for (size_t i = 0; i < n; i++) {
        for (int a = 0; a < dims; a++) {
            double da = data[i * (size_t)dims + (size_t)a] - mean[a];
            for (int b = a; b < dims; b++) {
                double db = data[i * (size_t)dims + (size_t)b] - mean[b];
                int idx = a * dims + b;
                kahan_add(&cov_sum[idx], &cov_comp[idx], da * db);
            }
        }
    }
    for (int a = 0; a < dims; a++) {
        for (int b = a; b < dims; b++) {
            double val = cov_sum[a * dims + b] / nf;
            cov[a * dims + b] = val;
            cov[b * dims + a] = val;
        }
    }
    double total = 0.0;
    for (int j = 0; j < dims; j++) {
        total += cov[j * dims + j];
    }
    if (!(total > 0.0)) {
        free(mean); free(mean_c); free(cov_sum); free(cov_comp); free(cov);
        free(residual); free(eigenvectors); free(v); free(w); free(next); free(ratios);
        free(constant_col);
        return 2;
    }
    memcpy(residual, cov, (size_t)dims * (size_t)dims * sizeof(double));
    uint64_t iterations = 0;
    for (int comp = 0; comp < components; comp++) {
        double residual_norm_sq = 0.0;
        for (int idx = 0; idx < dims * dims; idx++) {
            residual_norm_sq += residual[idx] * residual[idx];
        }
        if (sqrt(residual_norm_sq) <= total * tol) {
            free(mean); free(mean_c); free(cov_sum); free(cov_comp); free(cov);
            free(residual); free(eigenvectors); free(v); free(w); free(next); free(ratios);
            free(constant_col);
            return 2;
        }
        uint64_t seed = (uint64_t)comp + 1ULL;
        double ss = 0.0;
        for (int j = 0; j < dims; j++) {
            uint64_t h = hash32(seed * 1000003ULL + (uint64_t)j * 7919ULL + 12345ULL);
            double x = (double)h / 4294967296.0 - 0.5;
            v[j] = x;
            ss += x * x;
        }
        double norm0 = sqrt(ss);
        for (int j = 0; j < dims; j++) {
            v[j] /= norm0;
        }
        int converged = 0;
        for (uint64_t it = 0; it < max_iter; it++) {
            iterations++;
            for (int i = 0; i < dims; i++) {
                double acc = 0.0;
                for (int j = 0; j < dims; j++) {
                    acc += residual[i * dims + j] * v[j];
                }
                w[i] = acc;
            }
            for (int pass = 0; pass < 2; pass++) {
                for (int prev = 0; prev < comp; prev++) {
                    double dot = 0.0;
                    for (int i = 0; i < dims; i++) {
                        dot += w[i] * eigenvectors[prev * dims + i];
                    }
                    for (int i = 0; i < dims; i++) {
                        w[i] -= dot * eigenvectors[prev * dims + i];
                    }
                }
            }
            double norm_sq = 0.0;
            for (int i = 0; i < dims; i++) {
                norm_sq += w[i] * w[i];
            }
            double norm = sqrt(norm_sq);
            for (int i = 0; i < dims; i++) {
                next[i] = w[i] / norm;
            }
            double diff_sq = 0.0;
            for (int i = 0; i < dims; i++) {
                double d = next[i] - v[i];
                diff_sq += d * d;
            }
            for (int i = 0; i < dims; i++) {
                v[i] = next[i];
            }
            if (sqrt(diff_sq) <= tol) {
                converged = 1;
                break;
            }
        }
        if (!converged) {
            free(mean); free(mean_c); free(cov_sum); free(cov_comp); free(cov);
            free(residual); free(eigenvectors); free(v); free(w); free(next); free(ratios);
            free(constant_col);
            return 1;
        }
        int sign_idx = 0;
        double best_abs = fabs(v[0]);
        for (int j = 1; j < dims; j++) {
            double a = fabs(v[j]);
            if (a > best_abs) {
                best_abs = a;
                sign_idx = j;
            }
        }
        if (v[sign_idx] < 0.0) {
            for (int j = 0; j < dims; j++) {
                v[j] = -v[j];
            }
        }
        double lambda = 0.0;
        for (int i = 0; i < dims; i++) {
            double row = 0.0;
            for (int j = 0; j < dims; j++) {
                row += cov[i * dims + j] * v[j];
            }
            lambda += v[i] * row;
        }
        if (lambda < 0.0 || lambda <= total * tol) {
            free(mean); free(mean_c); free(cov_sum); free(cov_comp); free(cov);
            free(residual); free(eigenvectors); free(v); free(w); free(next); free(ratios);
            free(constant_col);
            return 2;
        }
        ratios[comp] = lambda / total;
        for (int j = 0; j < dims; j++) {
            eigenvectors[comp * dims + j] = v[j];
        }
        for (int i = 0; i < dims; i++) {
            for (int j = 0; j < dims; j++) {
                residual[i * dims + j] -= lambda * v[i] * v[j];
            }
        }
    }
    *iterations_out = iterations;
    *total_out = total;
    *ratio0_out = ratios[0];
    free(mean); free(mean_c); free(cov_sum); free(cov_comp); free(cov);
    free(residual); free(eigenvectors); free(v); free(w); free(next); free(ratios);
    free(constant_col);
    return 0;
}

static void run_pca_one(const char *tag, size_t n, int dims) {
    double *data = (double *)malloc(n * (size_t)dims * sizeof(double));
    if (!data) {
        return;
    }
    make_pca_data((uint64_t)n, dims, data);
    uint64_t iterations = 0;
    double total = 0.0;
    double ratio0 = 0.0;
    unsigned long long t0 = now_ns();
    int status = fit_pca_generic(data, n, dims, 2, 500, 1e-10, &iterations, &total, &ratio0);
    unsigned long long t1 = now_ns();
    if (status == 0) {
        printf("lang=c algo=%s n=%zu dims=%d components=2 iterations=%llu total_variance=%.17g ratio_0=%.17g fit_ns=%llu\n",
               tag, n, dims, (unsigned long long)iterations, total, ratio0, t1 - t0);
    }
    free(data);
}

static void run_pca(void) {
    const size_t pca_ns[] = {25000, 100000, 400000, 1600000, 6400000};
    for (size_t s = 0; s < sizeof(pca_ns) / sizeof(pca_ns[0]); s++) {
        run_pca_one("pca_n", pca_ns[s], 4);
    }
    const int pca_ds[] = {4, 16, 64, 256};
    for (size_t s = 0; s < sizeof(pca_ds) / sizeof(pca_ds[0]); s++) {
        run_pca_one("pca_d", 10000, pca_ds[s]);
    }
}

static void weak_pca_rows4(double *data, double lam2) {
    double b = sqrt(lam2);
    for (int row = 0; row < 4; row++) {
        double su = (row == 0 || row == 1) ? 1.0 : -1.0;
        double sv = (row == 0 || row == 2) ? 1.0 : -1.0;
        for (int j = 0; j < 4; j++) {
            double u = 0.5;
            double v = (j % 2 == 0) ? 0.5 : -0.5;
            data[row * 4 + j] = su * u + sv * b * v;
        }
    }
}

static int scaling_edge_check(void) {
    const double tol = 1e-12;
    double constant[16];
    for (int i = 0; i < 16; i++) constant[i] = 0.1;
    uint64_t iterations = 0;
    double total = 0.0, ratio0 = 0.0;
    if (fit_pca_generic(constant, 4, 4, 1, 500, tol, &iterations, &total, &ratio0) != 2) {
        fprintf(stderr, "scaling_c edge-check: constant columns not rejected\n");
        return 1;
    }
    double weak[16];
    weak_pca_rows4(weak, 3.9e-12);
    if (fit_pca_generic(weak, 4, 4, 2, 500, tol, &iterations, &total, &ratio0) != 0) {
        fprintf(stderr, "scaling_c edge-check: weak component rejected\n");
        return 1;
    }
    double very_weak[16];
    weak_pca_rows4(very_weak, 0.5e-12);
    if (fit_pca_generic(very_weak, 4, 4, 2, 500, tol, &iterations, &total, &ratio0) != 2) {
        fprintf(stderr, "scaling_c edge-check: weak cutoff not enforced\n");
        return 1;
    }
    printf("scaling_c --edge-check: ok\n");
    return 0;
}

int main(int argc, char **argv) {
    if (argc > 1 && strcmp(argv[1], "--edge-check") == 0) {
        return scaling_edge_check();
    }
    run_knn();
    run_kmeans();
    run_pca();
    return 0;
}
