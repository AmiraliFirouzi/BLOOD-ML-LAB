/* C baseline for the two-layer MLP backpropagation benchmark.
 * Same data, deterministic initialization, sigmoid, softplus cross-entropy,
 * Kahan-compensated gradient sums, full-batch update rule, and hyperparameters
 * as benchmarks/blood/mlp/main.blood. Only the fit is timed.
 * Default mode prints one key=value line. `--history` prints `epoch,train_loss`
 * for epochs 0..300 (loss before each update, then the final loss), not timed.
 * Portable C11: timespec_get works on Windows (UCRT), Linux and macOS.
 *
 * Build:
 *   clang -O3 -o results/tmp/mlp_c benchmarks/c/mlp.c -lm
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MLP_N_TRAIN 1000
#define MLP_N_TEST 400
#define MLP_HIDDEN 4
#define MLP_MAX_HIDDEN 4
#define MLP_EPOCHS 300
#define MLP_LR 2.0
#define MLP_SEED 7
#define MLP_SPREAD 0.6

typedef struct {
    double x1;
    double x2;
    int label;
} Sample;

typedef struct {
    double w1x1[MLP_MAX_HIDDEN];
    double w1x2[MLP_MAX_HIDDEN];
    double b1[MLP_MAX_HIDDEN];
    double w2[MLP_MAX_HIDDEN];
    double b2;
} Model;

typedef struct {
    double w1x1[MLP_MAX_HIDDEN];
    double w1x2[MLP_MAX_HIDDEN];
    double b1[MLP_MAX_HIDDEN];
    double w2[MLP_MAX_HIDDEN];
    double b2;
} Gradient;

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

static double mlp_weight(uint64_t seed, uint64_t index) {
    uint64_t base = (seed % 4294967296ULL) * 1000003ULL;
    uint64_t h = hash32(base + index * 7919ULL + 12345ULL);
    return (double)h / 4294967296.0 - 0.5;
}

static void make_data(Sample *pts, uint64_t start, size_t n) {
    for (size_t k = 0; k < n; k++) {
        uint64_t i = start + (uint64_t)k;
        uint64_t q = i % 4ULL;
        double cx = (q == 1ULL || q == 3ULL) ? 1.0 : -1.0;
        double cy = (q >= 2ULL) ? 1.0 : -1.0;
        int label = (q == 0ULL || q == 3ULL);
        double u1 = (double)hash32(i) / 4294967296.0;
        double u2 = (double)hash32(i + 100003ULL) / 4294967296.0;
        pts[k].x1 = cx + MLP_SPREAD * (2.0 * u1 - 1.0);
        pts[k].x2 = cy + MLP_SPREAD * (2.0 * u2 - 1.0);
        pts[k].label = label;
    }
}

static double sigmoid(double z) {
    if (z >= 0.0) {
        return 1.0 / (1.0 + exp(-z));
    }
    double e = exp(z);
    return e / (1.0 + e);
}

static double softplus(double z) {
    double m = z > 0.0 ? z : 0.0;
    return m + log1p(exp(-fabs(z)));
}

static void init_model(Model *m, uint64_t seed, size_t hidden) {
    memset(m, 0, sizeof(*m));
    for (size_t j = 0; j < hidden; j++) {
        m->w1x1[j] = mlp_weight(seed, (uint64_t)j);
        m->w1x2[j] = mlp_weight(seed, (uint64_t)hidden + (uint64_t)j);
        m->b1[j] = 0.0;
        m->w2[j] = mlp_weight(seed, 2ULL * (uint64_t)hidden + (uint64_t)j);
    }
    m->b2 = 0.0;
}

static void kahan_add(double *sum, double *c, double x) {
    double y = x - *c;
    double t = *sum + y;
    *c = (t - *sum) - y;
    *sum = t;
}

/* Layout: w1x1 [0..H), w1x2 [H..2H), b1 [2H..3H), w2 [3H..4H), b2 [4H]. */
static Gradient mlp_gradient(const Model *m, const Sample *data, size_t n, size_t hidden) {
    double g[4 * MLP_MAX_HIDDEN + 1] = {0.0};
    double c[4 * MLP_MAX_HIDDEN + 1] = {0.0};
    double hs[MLP_MAX_HIDDEN];
    for (size_t i = 0; i < n; i++) {
        double x1 = data[i].x1;
        double x2 = data[i].x2;
        for (size_t j = 0; j < hidden; j++) {
            double pre = m->w1x1[j] * x1 + m->w1x2[j] * x2 + m->b1[j];
            hs[j] = sigmoid(pre);
        }
        double z = m->b2;
        for (size_t j = 0; j < hidden; j++) {
            z += m->w2[j] * hs[j];
        }
        double p = sigmoid(z);
        double target = data[i].label ? 1.0 : 0.0;
        double delta = p - target;

        kahan_add(&g[4 * hidden], &c[4 * hidden], delta);
        for (size_t j = 0; j < hidden; j++) {
            double hj = hs[j];
            kahan_add(&g[3 * hidden + j], &c[3 * hidden + j], delta * hj);
            double d_h = delta * m->w2[j] * hj * (1.0 - hj);
            kahan_add(&g[2 * hidden + j], &c[2 * hidden + j], d_h);
            kahan_add(&g[j], &c[j], d_h * x1);
            kahan_add(&g[hidden + j], &c[hidden + j], d_h * x2);
        }
    }
    double nf = (double)n;
    Gradient out;
    memset(&out, 0, sizeof(out));
    for (size_t j = 0; j < hidden; j++) {
        out.w1x1[j] = g[j] / nf;
        out.w1x2[j] = g[hidden + j] / nf;
        out.b1[j] = g[2 * hidden + j] / nf;
        out.w2[j] = g[3 * hidden + j] / nf;
    }
    out.b2 = g[4 * hidden] / nf;
    return out;
}

static Model apply_gradient(const Model *m, const Gradient *g, size_t hidden, double lr) {
    Model next = *m;
    for (size_t j = 0; j < hidden; j++) {
        next.w1x1[j] = m->w1x1[j] - lr * g->w1x1[j];
        next.w1x2[j] = m->w1x2[j] - lr * g->w1x2[j];
        next.b1[j] = m->b1[j] - lr * g->b1[j];
        next.w2[j] = m->w2[j] - lr * g->w2[j];
    }
    next.b2 = m->b2 - lr * g->b2;
    return next;
}

__attribute__((noinline))
static Model fit(const Sample *data, size_t n, size_t hidden, size_t epochs,
                 double lr, uint64_t seed) {
    Model m;
    init_model(&m, seed, hidden);
    for (size_t epoch = 0; epoch < epochs; epoch++) {
        Gradient g = mlp_gradient(&m, data, n, hidden);
        m = apply_gradient(&m, &g, hidden, lr);
    }
    return m;
}

static double score(const Model *m, double x1, double x2, size_t hidden) {
    double z = m->b2;
    for (size_t j = 0; j < hidden; j++) {
        double pre = m->w1x1[j] * x1 + m->w1x2[j] * x2 + m->b1[j];
        z += m->w2[j] * sigmoid(pre);
    }
    return z;
}

static double log_loss(const Model *m, const Sample *data, size_t n, size_t hidden) {
    double total = 0.0, c = 0.0;
    for (size_t i = 0; i < n; i++) {
        double z = score(m, data[i].x1, data[i].x2, hidden);
        double li = data[i].label ? softplus(-z) : softplus(z);
        kahan_add(&total, &c, li);
    }
    return total / (double)n;
}

static double accuracy(const Model *m, const Sample *data, size_t n, size_t hidden) {
    size_t correct = 0;
    for (size_t i = 0; i < n; i++) {
        int predicted = score(m, data[i].x1, data[i].x2, hidden) >= 0.0;
        if (predicted == data[i].label) {
            correct++;
        }
    }
    return (double)correct / (double)n;
}

static size_t predicted_positives(const Model *m, const Sample *data, size_t n, size_t hidden) {
    size_t positives = 0;
    for (size_t i = 0; i < n; i++) {
        if (score(m, data[i].x1, data[i].x2, hidden) >= 0.0) {
            positives++;
        }
    }
    return positives;
}

static void print_history(const Sample *data, size_t n, size_t hidden,
                          size_t epochs, double lr, uint64_t seed) {
    Model m;
    init_model(&m, seed, hidden);
    for (size_t epoch = 0; epoch <= epochs; epoch++) {
        printf("%zu,%.17g\n", epoch, log_loss(&m, data, n, hidden));
        if (epoch == epochs) {
            break;
        }
        Gradient g = mlp_gradient(&m, data, n, hidden);
        m = apply_gradient(&m, &g, hidden, lr);
    }
}

int main(int argc, char **argv) {
    volatile size_t n_train_v = MLP_N_TRAIN;
    volatile size_t n_test_v = MLP_N_TEST;
    volatile size_t hidden_v = MLP_HIDDEN;
    volatile size_t epochs_v = MLP_EPOCHS;
    volatile double lr_v = MLP_LR;
    volatile uint64_t seed_v = MLP_SEED;
    const size_t n_train = n_train_v;
    const size_t n_test = n_test_v;
    const size_t hidden = hidden_v;
    const size_t epochs = epochs_v;
    const double lr = lr_v;
    const uint64_t seed = seed_v;
    Sample *train = (Sample *)malloc(n_train * sizeof(Sample));
    Sample *holdout = (Sample *)malloc(n_test * sizeof(Sample));
    if (train == NULL || holdout == NULL) {
        free(train);
        free(holdout);
        return 1;
    }
    make_data(train, 0, n_train);
    make_data(holdout, n_train, n_test);

    if (argc > 1 && strcmp(argv[1], "--history") == 0) {
        print_history(train, n_train, hidden, epochs, lr, seed);
        free(train);
        free(holdout);
        return 0;
    }

    unsigned long long t0 = now_ns();
    Model m = fit(train, n_train, hidden, epochs, lr, seed);
    unsigned long long t1 = now_ns();

    double train_loss = log_loss(&m, train, n_train, hidden);
    double train_acc = accuracy(&m, train, n_train, hidden);
    double test_loss = log_loss(&m, holdout, n_test, hidden);
    double test_acc = accuracy(&m, holdout, n_test, hidden);
    size_t positives = predicted_positives(&m, holdout, n_test, hidden);
    printf(
        "lang=c n=%d test_n=%d hidden=%d epochs=%d lr=%.17g seed=%d spread=%.17g "
        "w1x1_0=%.17g w1x1_1=%.17g w1x1_2=%.17g w1x1_3=%.17g "
        "w1x2_0=%.17g w1x2_1=%.17g w1x2_2=%.17g w1x2_3=%.17g "
        "b1_0=%.17g b1_1=%.17g b1_2=%.17g b1_3=%.17g "
        "w2_0=%.17g w2_1=%.17g w2_2=%.17g w2_3=%.17g b2=%.17g "
        "train_loss=%.17g train_accuracy=%.17g test_loss=%.17g test_accuracy=%.17g "
        "predicted_true=%zu fit_ns=%llu\n",
        (int)n_train, (int)n_test, (int)hidden, (int)epochs, lr, (int)seed, MLP_SPREAD,
        m.w1x1[0], m.w1x1[1], m.w1x1[2], m.w1x1[3],
        m.w1x2[0], m.w1x2[1], m.w1x2[2], m.w1x2[3],
        m.b1[0], m.b1[1], m.b1[2], m.b1[3],
        m.w2[0], m.w2[1], m.w2[2], m.w2[3], m.b2,
        train_loss, train_acc, test_loss, test_acc, positives, t1 - t0
    );
    free(train);
    free(holdout);
    return 0;
}
