/* C baseline for the Gaussian naive Bayes benchmark.
 * Same dataset, two-pass compensated moment estimates, variance floor, stable log-posterior
 * and log-loss evaluation as benchmarks/blood/naive_bayes/main.blood. Only the fit is timed.
 * Default mode prints one key=value line; `--sweep` prints
 * `floor,train_accuracy,test_accuracy,test_log_loss,predicted_true` (not timed).
 * Portable C11: timespec_get works on Windows (UCRT), Linux and macOS.
 *
 * Build:
 *   clang -O3 -o results/tmp/naive_bayes_c benchmarks/c/naive_bayes.c -lm
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define NB_PI 3.14159265358979323846264338327950288

static unsigned long long now_ns(void) {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (unsigned long long)ts.tv_sec * 1000000000ULL + (unsigned long long)ts.tv_nsec;
}

typedef struct {
    double x1;
    double x2;
    int label;
} Sample;

typedef struct {
    double prior;
    double mean1;
    double mean2;
    double var1;
    double var2;
} GaussianClass;

typedef struct {
    GaussianClass class_false;
    GaussianClass class_true;
    uint64_t count_false;
    uint64_t count_true;
    double variance_floor;
} Model;

static uint64_t hash32(uint64_t i) {
    uint64_t h0 = (i * 2654435761ULL + 1013904223ULL) % 4294967296ULL;
    uint64_t h1 = h0 ^ (h0 / 65536ULL);
    uint64_t h2 = (h1 * 1597334677ULL + 3812015801ULL) % 4294967296ULL;
    return h2 ^ (h2 / 8192ULL);
}

static void make_points(uint64_t start, uint64_t n, Sample *out) {
    for (uint64_t k = 0; k < n; k++) {
        uint64_t i = start + k;
        int label = (i % 2ULL) == 0ULL;
        double center = label ? 1.0 : -1.0;
        double z1 = -6.0;
        double z2 = -6.0;
        for (uint64_t j = 0; j < 12; j++) {
            z1 += (double)hash32(i + 101ULL * j + 17ULL) / 4294967296.0;
            z2 += (double)hash32(i + 100003ULL + 101ULL * j + 17ULL) / 4294967296.0;
        }
        out[k].x1 = center + 1.25 * z1;
        out[k].x2 = center + 1.25 * z2;
        out[k].label = label;
    }
}

static void kahan_add(double *sum, double *c, double x) {
    double y = x - *c;
    double t = *sum + y;
    *c = (t - *sum) - y;
    *sum = t;
}

static Model fit_naive_bayes(const Sample *data, size_t n, double variance_floor) {
    uint64_t count_false = 0;
    uint64_t count_true = 0;
    double f1 = 0.0, cf1 = 0.0, f2 = 0.0, cf2 = 0.0;
    double t1 = 0.0, ct1 = 0.0, t2 = 0.0, ct2 = 0.0;
    for (size_t i = 0; i < n; i++) {
        if (data[i].label) {
            count_true++;
            kahan_add(&t1, &ct1, data[i].x1);
            kahan_add(&t2, &ct2, data[i].x2);
        } else {
            count_false++;
            kahan_add(&f1, &cf1, data[i].x1);
            kahan_add(&f2, &cf2, data[i].x2);
        }
    }
    double nf = (double)count_false;
    double nt = (double)count_true;
    double mf1 = f1 / nf, mf2 = f2 / nf;
    double mt1 = t1 / nt, mt2 = t2 / nt;

    double sf1 = 0.0, csf1 = 0.0, sf2 = 0.0, csf2 = 0.0;
    double st1 = 0.0, cst1 = 0.0, st2 = 0.0, cst2 = 0.0;
    for (size_t i = 0; i < n; i++) {
        if (data[i].label) {
            double d1 = data[i].x1 - mt1;
            double d2 = data[i].x2 - mt2;
            kahan_add(&st1, &cst1, d1 * d1);
            kahan_add(&st2, &cst2, d2 * d2);
        } else {
            double d1 = data[i].x1 - mf1;
            double d2 = data[i].x2 - mf2;
            kahan_add(&sf1, &csf1, d1 * d1);
            kahan_add(&sf2, &csf2, d2 * d2);
        }
    }
    Model m;
    m.count_false = count_false;
    m.count_true = count_true;
    m.variance_floor = variance_floor;
    m.class_false.prior = nf / (double)n;
    m.class_false.mean1 = mf1;
    m.class_false.mean2 = mf2;
    m.class_false.var1 = sf1 / nf > variance_floor ? sf1 / nf : variance_floor;
    m.class_false.var2 = sf2 / nf > variance_floor ? sf2 / nf : variance_floor;
    m.class_true.prior = nt / (double)n;
    m.class_true.mean1 = mt1;
    m.class_true.mean2 = mt2;
    m.class_true.var1 = st1 / nt > variance_floor ? st1 / nt : variance_floor;
    m.class_true.var2 = st2 / nt > variance_floor ? st2 / nt : variance_floor;
    return m;
}

static double log_density(double x, double mean, double var) {
    double d = x - mean;
    return -0.5 * (log(2.0 * NB_PI * var) + (d * d) / var);
}

static double class_log_joint(const GaussianClass *c, const Sample *s) {
    return log(c->prior) + log_density(s->x1, c->mean1, c->var1)
        + log_density(s->x2, c->mean2, c->var2);
}

static int predict(const Model *m, const Sample *s) {
    double lf = class_log_joint(&m->class_false, s);
    double lt = class_log_joint(&m->class_true, s);
    return lt >= lf;
}

static void evaluate(const Model *m, const Sample *data, size_t n,
                     double *accuracy, double *log_loss, uint64_t *positive) {
    uint64_t correct = 0;
    uint64_t pos = 0;
    double total = 0.0;
    double c = 0.0;
    for (size_t i = 0; i < n; i++) {
        double lf = class_log_joint(&m->class_false, &data[i]);
        double lt = class_log_joint(&m->class_true, &data[i]);
        int pred = lt >= lf;
        if (pred) {
            pos++;
        }
        if (pred == data[i].label) {
            correct++;
        }
        double hi = lt > lf ? lt : lf;
        double lo = lt > lf ? lf : lt;
        double chosen = data[i].label ? lt : lf;
        double tail = log1p(exp(lo - hi));
        double loss = chosen == hi ? tail : (hi - chosen) + tail;
        kahan_add(&total, &c, loss);
    }
    *accuracy = (double)correct / (double)n;
    *log_loss = total / (double)n;
    *positive = pos;
}

static double floor_at(uint64_t i) {
    static const double floors[10] = {0.25, 1.0, 2.0, 4.0, 8.0, 12.0, 16.0, 24.0, 32.0, 64.0};
    return floors[i];
}

int main(int argc, char **argv) {
    int large = argc > 1 && strcmp(argv[1], "--large") == 0;
    const size_t n_train = large ? 10000000 : 200000;
    const size_t n_test = large ? 250000 : 50000;
    Sample *train = (Sample *)malloc(n_train * sizeof(Sample));
    Sample *test = (Sample *)malloc(n_test * sizeof(Sample));
    if (!train || !test) {
        free(train);
        free(test);
        return 1;
    }
    make_points(0, n_train, train);
    make_points(n_train, n_test, test);

    if (argc > 1 && strcmp(argv[1], "--sweep") == 0) {
        for (uint64_t i = 0; i < 10; i++) {
            double floor = floor_at(i);
            Model m = fit_naive_bayes(train, n_train, floor);
            double train_acc, train_loss, test_acc, test_loss;
            uint64_t train_pos, test_pos;
            evaluate(&m, train, n_train, &train_acc, &train_loss, &train_pos);
            evaluate(&m, test, n_test, &test_acc, &test_loss, &test_pos);
            printf("%.17g,%.17g,%.17g,%.17g,%llu\n", floor, train_acc, test_acc,
                   test_loss, (unsigned long long)test_pos);
        }
        free(train);
        free(test);
        return 0;
    }

    unsigned long long t0 = now_ns();
    Model m = fit_naive_bayes(train, n_train, 1e-6);
    unsigned long long t1 = now_ns();
    double train_acc, train_loss, test_acc, test_loss;
    uint64_t train_pos, test_pos;
    evaluate(&m, train, n_train, &train_acc, &train_loss, &train_pos);
    evaluate(&m, test, n_test, &test_acc, &test_loss, &test_pos);
    printf("lang=c n_train=%zu n_test=%zu variance_floor=%.17g "
           "count_false=%llu count_true=%llu prior_false=%.17g prior_true=%.17g "
           "mean_false_x1=%.17g mean_false_x2=%.17g mean_true_x1=%.17g mean_true_x2=%.17g "
           "var_false_x1=%.17g var_false_x2=%.17g var_true_x1=%.17g var_true_x2=%.17g "
           "train_accuracy=%.17g test_accuracy=%.17g test_log_loss=%.17g "
           "predicted_true=%llu fit_ns=%llu\n",
           n_train, n_test, 1e-6,
           (unsigned long long)m.count_false, (unsigned long long)m.count_true,
           m.class_false.prior, m.class_true.prior,
           m.class_false.mean1, m.class_false.mean2,
           m.class_true.mean1, m.class_true.mean2,
           m.class_false.var1, m.class_false.var2,
           m.class_true.var1, m.class_true.var2,
           train_acc, test_acc, test_loss, (unsigned long long)test_pos,
           (unsigned long long)(t1 - t0));
    free(train);
    free(test);
    return 0;
}
