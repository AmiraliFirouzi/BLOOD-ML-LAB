/* C baseline for the PCA benchmark.
 * Same 4D dataset, population covariance with Kahan sums, deterministic power iteration
 * with orthogonalization and Hotelling deflation, canonical eigenvector signs, and
 * convergence tolerance as benchmarks/blood/pca/main.blood. Only the fit is timed.
 * Default mode prints one key=value line; `--sweep` prints
 * `components,cumulative_explained_variance` for 1..4 components (not timed).
 * Portable C11: timespec_get works on Windows (UCRT), Linux and macOS.
 *
 * Build:
 *   clang -O3 -o results/tmp/pca_c benchmarks/c/pca.c
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define PCA_DIMS 4
#define PCA_COMPONENTS 2
#define PCA_MAX_ITER 500
#define PCA_TOL 1e-12
#define PCA_N 100000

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

static void make_data(uint64_t n, double *data) {
    for (uint64_t i = 0; i < n; i++) {
        double z0 = 2.0 * ((double)hash32(i + 17ULL) / 4294967296.0) - 1.0;
        double z1 = 2.0 * ((double)hash32(i + 100020ULL) / 4294967296.0) - 1.0;
        double z2 = 2.0 * ((double)hash32(i + 200023ULL) / 4294967296.0) - 1.0;
        double z3 = 2.0 * ((double)hash32(i + 300026ULL) / 4294967296.0) - 1.0;
        double w0 = 3.0 * z0;
        double w1 = 2.0 * z1;
        double w2 = z2;
        double w3 = 0.5 * z3;
        data[i * 4 + 0] = 0.5 * (w0 + w1 + w2 + w3);
        data[i * 4 + 1] = 0.5 * (w0 - w1 + w2 - w3);
        data[i * 4 + 2] = 0.5 * (w0 + w1 - w2 - w3);
        data[i * 4 + 3] = 0.5 * (w0 - w1 - w2 + w3);
    }
}

static void kahan_add(double *sum, double *c, double x) {
    double y = x - *c;
    double t = *sum + y;
    *c = (t - *sum) - y;
    *sum = t;
}

typedef struct {
    double mean[PCA_DIMS];
    double covariance[PCA_DIMS * PCA_DIMS];
    double eigenvalues[PCA_DIMS];
    double eigenvectors[PCA_DIMS * PCA_DIMS];
    double ratios[PCA_DIMS];
    double total_variance;
    uint64_t iterations;
} PcaModel;

static void initial_vector(int dims, int component, double *v) {
    uint64_t seed = (uint64_t)component + 1;
    double ss = 0.0;
    for (int j = 0; j < dims; j++) {
        uint64_t h = hash32(seed * 1000003ULL + (uint64_t)j * 7919ULL + 12345ULL);
        double x = (double)h / 4294967296.0 - 0.5;
        v[j] = x;
        ss += x * x;
    }
    double norm = sqrt(ss);
    for (int j = 0; j < dims; j++) {
        v[j] /= norm;
    }
}

__attribute__((noinline))
static int fit_pca(const double *data, size_t n, int dims, int components,
                   uint64_t max_iter, double tol, PcaModel *m) {
    int constant_col[PCA_DIMS] = {0};
    for (int j = 0; j < dims; j++) {
        double first = data[j];
        int same = 1;
        for (size_t i = 1; i < n; i++) {
            if (data[i * (size_t)dims + (size_t)j] != first) {
                same = 0;
                break;
            }
        }
        constant_col[j] = same;
    }
    double mean[PCA_DIMS] = {0.0};
    double mean_c[PCA_DIMS] = {0.0};
    for (size_t i = 0; i < n; i++) {
        for (int j = 0; j < dims; j++) {
            kahan_add(&mean[j], &mean_c[j], data[i * (size_t)dims + j]);
        }
    }
    double nf = (double)n;
    for (int j = 0; j < dims; j++) {
        m->mean[j] = constant_col[j] ? data[j] : mean[j] / nf;
    }
    double cov_sum[PCA_DIMS * PCA_DIMS] = {0.0};
    double cov_comp[PCA_DIMS * PCA_DIMS] = {0.0};
    for (size_t i = 0; i < n; i++) {
        for (int a = 0; a < dims; a++) {
            double da = data[i * (size_t)dims + a] - m->mean[a];
            for (int b = a; b < dims; b++) {
                double db = data[i * (size_t)dims + b] - m->mean[b];
                int idx = a * dims + b;
                kahan_add(&cov_sum[idx], &cov_comp[idx], da * db);
            }
        }
    }
    for (int a = 0; a < dims; a++) {
        for (int b = a; b < dims; b++) {
            double val = cov_sum[a * dims + b] / nf;
            m->covariance[a * dims + b] = val;
            m->covariance[b * dims + a] = val;
        }
    }
    double total = 0.0;
    for (int j = 0; j < dims; j++) {
        total += m->covariance[j * dims + j];
    }
    m->total_variance = total;
    if (!(total > 0.0)) {
        return 2;
    }

    double residual[PCA_DIMS * PCA_DIMS];
    memcpy(residual, m->covariance, sizeof(double) * (size_t)(dims * dims));
    uint64_t iterations = 0;

    for (int comp = 0; comp < components; comp++) {
        double residual_norm_sq = 0.0;
        for (int idx = 0; idx < dims * dims; idx++) {
            residual_norm_sq += residual[idx] * residual[idx];
        }
        if (sqrt(residual_norm_sq) <= total * tol) {
            return 2;
        }
        double v[PCA_DIMS];
        double w[PCA_DIMS];
        double next[PCA_DIMS];
        initial_vector(dims, comp, v);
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
                        dot += w[i] * m->eigenvectors[prev * dims + i];
                    }
                    for (int i = 0; i < dims; i++) {
                        w[i] -= dot * m->eigenvectors[prev * dims + i];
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
                row += m->covariance[i * dims + j] * v[j];
            }
            lambda += v[i] * row;
        }
        if (lambda < 0.0 || lambda <= total * tol) {
            return 2;
        }
        m->eigenvalues[comp] = lambda;
        m->ratios[comp] = lambda / total;
        for (int j = 0; j < dims; j++) {
            m->eigenvectors[comp * dims + j] = v[j];
        }
        for (int i = 0; i < dims; i++) {
            for (int j = 0; j < dims; j++) {
                residual[i * dims + j] -= lambda * v[i] * v[j];
            }
        }
    }
    m->iterations = iterations;
    return 0;
}

static int edge_close(double a, double b, double tol) {
    return fabs(a - b) <= tol;
}

static int edge_check(void) {
    PcaModel m;
    double constant_data[16];
    for (int i = 0; i < 16; i++) {
        constant_data[i] = 0.1;
    }
    if (fit_pca(constant_data, 4, 4, 1, 500, 1e-12, &m) != 2) {
        return 1;
    }
    double collinear[16] = {
        1.0, 1.0, 0.0, 0.0, 2.0, 2.0, 0.0, 0.0,
        -1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    };
    if (fit_pca(collinear, 4, 4, 2, 500, 1e-12, &m) != 2) {
        return 2;
    }
    double b = sqrt(3.9e-12);
    double weak[16];
    for (int row = 0; row < 4; row++) {
        double su = (row == 0 || row == 1) ? 1.0 : -1.0;
        double sv = (row == 0 || row == 2) ? 1.0 : -1.0;
        for (int j = 0; j < 4; j++) {
            double u = 0.5;
            double v = (j % 2 == 0) ? 0.5 : -0.5;
            weak[row * 4 + j] = su * u + sv * b * v;
        }
    }
    if (fit_pca(weak, 4, 4, 2, 500, 1e-12, &m) != 0) {
        return 3;
    }
    if (!edge_close(m.eigenvalues[0], 1.0, 1e-9)) {
        return 4;
    }
    if (!edge_close(m.eigenvalues[1], 3.9e-12, 1e-14)) {
        return 5;
    }
    double n0 = 0.0, n1 = 0.0, dot = 0.0;
    for (int j = 0; j < 4; j++) {
        double a0 = m.eigenvectors[j];
        double a1 = m.eigenvectors[4 + j];
        n0 += a0 * a0;
        n1 += a1 * a1;
        dot += a0 * a1;
    }
    if (!edge_close(n0, 1.0, 1e-9) || !edge_close(n1, 1.0, 1e-9) ||
        fabs(dot) > 1e-7) {
        return 6;
    }
    double very_weak[16];
    double b2 = sqrt(0.5e-12);
    for (int row = 0; row < 4; row++) {
        double su = (row == 0 || row == 1) ? 1.0 : -1.0;
        double sv = (row == 0 || row == 2) ? 1.0 : -1.0;
        for (int j = 0; j < 4; j++) {
            double u = 0.5;
            double v = (j % 2 == 0) ? 0.5 : -0.5;
            very_weak[row * 4 + j] = su * u + sv * b2 * v;
        }
    }
    if (fit_pca(very_weak, 4, 4, 2, 500, 1e-12, &m) != 2) {
        return 7;
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc > 1 && strcmp(argv[1], "--edge-check") == 0) {
        int status = edge_check();
        if (status == 0) {
            printf("pca edge check: ok\n");
        } else {
            fprintf(stderr, "pca edge check: failed (%d)\n", status);
        }
        return status;
    }
    int large = argc > 1 && strcmp(argv[1], "--large") == 0;
    volatile size_t n_v = (size_t)(large ? 5000000 : PCA_N);
    volatile int dims_v = PCA_DIMS;
    volatile int components_v = PCA_COMPONENTS;
    volatile uint64_t max_iter_v = PCA_MAX_ITER;
    volatile double tol_v = PCA_TOL;
    const size_t n = n_v;
    const int dims = dims_v;
    const int components = components_v;
    const uint64_t max_iter = max_iter_v;
    const double tol = tol_v;
    double *data = (double *)malloc(n * PCA_DIMS * sizeof(double));
    if (!data) {
        return 1;
    }
    make_data((uint64_t)n, data);
    if (argc > 1 && strcmp(argv[1], "--sweep") == 0) {
        for (int k = 1; k <= dims; k++) {
            PcaModel m;
            if (fit_pca(data, n, dims, k, max_iter, tol, &m) != 0) {
                free(data);
                return 1;
            }
            double cumulative = 0.0;
            for (int c = 0; c < k; c++) {
                cumulative += m.ratios[c];
            }
            printf("%d,%.17g\n", k, cumulative);
        }
        free(data);
        return 0;
    }
    unsigned long long t0 = now_ns();
    PcaModel m;
    int status = fit_pca(data, n, dims, components, max_iter, tol, &m);
    unsigned long long t1 = now_ns();
    if (status != 0) {
        free(data);
        return 1;
    }
    const double *cov = m.covariance;
    const double *ev = m.eigenvectors;
    printf("lang=c n=%d dims=%d components=%d max_iter=%d tol=%.17g iterations=%llu "
           "total_variance=%.17g mean_0=%.17g mean_1=%.17g mean_2=%.17g mean_3=%.17g "
           "cov_00=%.17g cov_01=%.17g cov_02=%.17g cov_03=%.17g cov_11=%.17g "
           "cov_12=%.17g cov_13=%.17g cov_22=%.17g cov_23=%.17g cov_33=%.17g "
           "eigenvalue_0=%.17g eigenvalue_1=%.17g explained_ratio_0=%.17g "
           "explained_ratio_1=%.17g eigenvector_0_0=%.17g eigenvector_0_1=%.17g "
           "eigenvector_0_2=%.17g eigenvector_0_3=%.17g eigenvector_1_0=%.17g "
           "eigenvector_1_1=%.17g eigenvector_1_2=%.17g eigenvector_1_3=%.17g "
           "fit_ns=%llu\n",
           (int)n, dims, components, (int)max_iter, tol,
           (unsigned long long)m.iterations, m.total_variance,
           m.mean[0], m.mean[1], m.mean[2], m.mean[3],
           cov[0], cov[1], cov[2], cov[3], cov[5], cov[6], cov[7],
           cov[10], cov[11], cov[15],
           m.eigenvalues[0], m.eigenvalues[1], m.ratios[0], m.ratios[1],
           ev[0], ev[1], ev[2], ev[3], ev[4], ev[5], ev[6], ev[7],
           (unsigned long long)(t1 - t0));
    free(data);
    return 0;
}
