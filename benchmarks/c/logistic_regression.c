/* C baseline for the binary logistic-regression benchmark.
 * Same dataset, formulas, evaluation order and Kahan summation as
 * benchmarks/blood/logistic_regression/main.blood. Only the fit is timed.
 * Portable C11: timespec_get works on Windows (UCRT), Linux and macOS.
 * Default mode prints one key=value line. `--history` prints `epoch,log_loss`
 * for epochs 0..100 (loss before each update, then the final loss), not timed.
 *
 * Build:
 *   clang -O3 -o results/tmp/logistic_regression_c benchmarks/c/logistic_regression.c -lm
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    double x1;
    double x2;
    int label;
} Sample;

static unsigned long long now_ns(void) {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (unsigned long long)ts.tv_sec * 1000000000ULL + (unsigned long long)ts.tv_nsec;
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
    return m + log(1.0 + exp(-fabs(z)));
}

typedef struct {
    double w1;
    double w2;
    double b;
} Model;

static Model batch_gradient(const Model *m, const Sample *data, size_t n) {
    double gw1 = 0.0, c1 = 0.0;
    double gw2 = 0.0, c2 = 0.0;
    double gb = 0.0, cb = 0.0;
    for (size_t i = 0; i < n; i++) {
        double z = m->w1 * data[i].x1 + m->w2 * data[i].x2 + m->b;
        double p = sigmoid(z);
        double err = p - (data[i].label ? 1.0 : 0.0);
        double term1 = err * data[i].x1 - c1;
        double t1 = gw1 + term1;
        c1 = (t1 - gw1) - term1;
        gw1 = t1;
        double term2 = err * data[i].x2 - c2;
        double t2 = gw2 + term2;
        c2 = (t2 - gw2) - term2;
        gw2 = t2;
        double termb = err - cb;
        double tb = gb + termb;
        cb = (tb - gb) - termb;
        gb = tb;
    }
    double nf = (double)n;
    Model g;
    g.w1 = gw1 / nf;
    g.w2 = gw2 / nf;
    g.b = gb / nf;
    return g;
}

static Model fit(const Sample *data, size_t n, int epochs, double lr) {
    Model m;
    m.w1 = 0.0;
    m.w2 = 0.0;
    m.b = 0.0;
    for (int epoch = 0; epoch < epochs; epoch++) {
        Model g = batch_gradient(&m, data, n);
        m.w1 -= lr * g.w1;
        m.w2 -= lr * g.w2;
        m.b -= lr * g.b;
    }
    return m;
}

static double log_loss(const Model *m, const Sample *data, size_t n) {
    double total = 0.0, c = 0.0;
    for (size_t i = 0; i < n; i++) {
        double z = m->w1 * data[i].x1 + m->w2 * data[i].x2 + m->b;
        double li = data[i].label ? softplus(-z) : softplus(z);
        double term = li - c;
        double t = total + term;
        c = (t - total) - term;
        total = t;
    }
    return total / (double)n;
}

static double accuracy(const Model *m, const Sample *data, size_t n) {
    size_t correct = 0;
    for (size_t i = 0; i < n; i++) {
        double z = m->w1 * data[i].x1 + m->w2 * data[i].x2 + m->b;
        int predicted = sigmoid(z) >= 0.5;
        if (predicted == data[i].label) {
            correct++;
        }
    }
    return (double)correct / (double)n;
}

static void print_history(const Sample *data, size_t n, int epochs, double lr) {
    Model m;
    m.w1 = 0.0;
    m.w2 = 0.0;
    m.b = 0.0;
    for (int epoch = 0; epoch <= epochs; epoch++) {
        printf("%d,%.17g\n", epoch, log_loss(&m, data, n));
        if (epoch == epochs) {
            break;
        }
        Model g = batch_gradient(&m, data, n);
        m.w1 -= lr * g.w1;
        m.w2 -= lr * g.w2;
        m.b -= lr * g.b;
    }
}

int main(int argc, char **argv) {
    const size_t n = 20000;
    const int epochs = 100;
    const double lr = 0.5;
    Sample *data = (Sample *)malloc(n * sizeof(Sample));
    if (data == NULL) {
        return 1;
    }
    for (size_t i = 0; i < n; i++) {
        int label = (i % 2 == 0);
        uint64_t h1 = ((uint64_t)i * 2654435761ULL) % 4294967296ULL;
        uint64_t h2 = (((uint64_t)i + 1ULL) * 2246822519ULL) % 4294967296ULL;
        double u1 = (double)h1 / 4294967296.0;
        double u2 = (double)h2 / 4294967296.0;
        double c = label ? 0.75 : -0.75;
        data[i].x1 = c + (2.0 * u1 - 1.0);
        data[i].x2 = c + (2.0 * u2 - 1.0);
        data[i].label = label;
    }

    if (argc > 1 && strcmp(argv[1], "--history") == 0) {
        print_history(data, n, epochs, lr);
        free(data);
        return 0;
    }

    unsigned long long t0 = now_ns();
    Model model = fit(data, n, epochs, lr);
    unsigned long long t1 = now_ns();

    double loss = log_loss(&model, data, n);
    double acc = accuracy(&model, data, n);
    printf("lang=c n=%zu epochs=%d lr=%g w1=%.17g w2=%.17g b=%.17g log_loss=%.17g accuracy=%.17g fit_ns=%llu\n",
           n, epochs, lr, model.w1, model.w2, model.b, loss, acc, t1 - t0);
    free(data);
    return 0;
}
