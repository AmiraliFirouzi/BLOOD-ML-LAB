/* C baseline for the descriptive-statistics and regression-metrics benchmark.
 * Same dataset, formulas, evaluation order and Kahan summation as
 * benchmarks/blood/descriptive_stats/main.blood. Only the statistic calls are timed.
 * Portable C11: timespec_get works on Windows (UCRT), Linux and macOS.
 *
 * Build:
 *   clang -O3 -o results/tmp/descriptive_stats_c benchmarks/c/descriptive_stats.c
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static unsigned long long now_ns(void) {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (unsigned long long)ts.tv_sec * 1000000000ULL + (unsigned long long)ts.tv_nsec;
}

static double stable_sum(const double *v, size_t n) {
    double sum = 0.0;
    double c = 0.0;
    for (size_t i = 0; i < n; i++) {
        double y = v[i] - c;
        double t = sum + y;
        c = (t - sum) - y;
        sum = t;
    }
    return sum;
}

static double mean(const double *v, size_t n) {
    return stable_sum(v, n) / (double)n;
}

static double variance(const double *v, size_t n) {
    double m = mean(v, n);
    double total = 0.0;
    double c = 0.0;
    for (size_t i = 0; i < n; i++) {
        double d = v[i] - m;
        double term = d * d - c;
        double t = total + term;
        c = (t - total) - term;
        total = t;
    }
    return total / (double)n;
}

static double covariance(const double *a, const double *b, size_t n) {
    double ma = mean(a, n);
    double mb = mean(b, n);
    double total = 0.0;
    double c = 0.0;
    for (size_t i = 0; i < n; i++) {
        double term = (a[i] - ma) * (b[i] - mb) - c;
        double t = total + term;
        c = (t - total) - term;
        total = t;
    }
    return total / (double)n;
}

static double correlation(const double *a, const double *b, size_t n) {
    double ma = mean(a, n);
    double mb = mean(b, n);
    double sxy = 0.0, cxy = 0.0;
    double sxx = 0.0, cxx = 0.0;
    double syy = 0.0, cyy = 0.0;
    for (size_t i = 0; i < n; i++) {
        double da = a[i] - ma;
        double db = b[i] - mb;
        double term_xy = da * db - cxy;
        double t_xy = sxy + term_xy;
        cxy = (t_xy - sxy) - term_xy;
        sxy = t_xy;
        double term_xx = da * da - cxx;
        double t_xx = sxx + term_xx;
        cxx = (t_xx - sxx) - term_xx;
        sxx = t_xx;
        double term_yy = db * db - cyy;
        double t_yy = syy + term_yy;
        cyy = (t_yy - syy) - term_yy;
        syy = t_yy;
    }
    return sxy / (sqrt(sxx) * sqrt(syy));
}

static double mse(const double *p, const double *y, size_t n) {
    double total = 0.0;
    double c = 0.0;
    for (size_t i = 0; i < n; i++) {
        double e = p[i] - y[i];
        double term = e * e - c;
        double t = total + term;
        c = (t - total) - term;
        total = t;
    }
    return total / (double)n;
}

static double mae(const double *p, const double *y, size_t n) {
    double total = 0.0;
    double c = 0.0;
    for (size_t i = 0; i < n; i++) {
        double term = fabs(p[i] - y[i]) - c;
        double t = total + term;
        c = (t - total) - term;
        total = t;
    }
    return total / (double)n;
}

static double r2(const double *p, const double *y, size_t n) {
    double mean_target = mean(y, n);
    double ss_res = 0.0, c_res = 0.0;
    double ss_tot = 0.0, c_tot = 0.0;
    for (size_t i = 0; i < n; i++) {
        double e = p[i] - y[i];
        double term_res = e * e - c_res;
        double t_res = ss_res + term_res;
        c_res = (t_res - ss_res) - term_res;
        ss_res = t_res;
        double d = y[i] - mean_target;
        double term_tot = d * d - c_tot;
        double t_tot = ss_tot + term_tot;
        c_tot = (t_tot - ss_tot) - term_tot;
        ss_tot = t_tot;
    }
    return 1.0 - ss_res / ss_tot;
}

int main(void) {
    const size_t n = 1024000;
    double *xs = (double *)malloc(n * sizeof(double));
    double *ys = (double *)malloc(n * sizeof(double));
    double *preds = (double *)malloc(n * sizeof(double));
    if (xs == NULL || ys == NULL || preds == NULL) {
        return 1;
    }
    for (size_t i = 0; i < n; i++) {
        double x = ((double)(i % 1024) - 511.5) / 512.0;
        double noise = (double)((i * 37) % 11) / 10.0 - 0.5;
        double pred = 2.0 * x + 1.5;
        xs[i] = x;
        ys[i] = pred + 0.25 * noise;
        preds[i] = pred;
    }

    unsigned long long t0 = now_ns();
    double mean_x = mean(xs, n);
    double var_x = variance(xs, n);
    double std_x = sqrt(var_x);
    double cov_xy = covariance(xs, ys, n);
    double corr_xy = correlation(xs, ys, n);
    double mse_v = mse(preds, ys, n);
    double mae_v = mae(preds, ys, n);
    double r2_v = r2(preds, ys, n);
    unsigned long long t1 = now_ns();

    printf("lang=c n=%zu mean_x=%.17g var_x=%.17g std_x=%.17g cov_xy=%.17g corr_xy=%.17g mse=%.17g mae=%.17g r2=%.17g fit_ns=%llu\n",
           n, mean_x, var_x, std_x, cov_xy, corr_xy, mse_v, mae_v, r2_v, t1 - t0);

    free(xs);
    free(ys);
    free(preds);
    return 0;
}
