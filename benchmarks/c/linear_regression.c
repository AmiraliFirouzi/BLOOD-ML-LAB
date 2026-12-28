/* C baseline for the linear-regression gradient-descent benchmark.
 * Same dataset, update rule and hyperparameters as
 * benchmarks/blood/linear_regression/main.blood. Only the fit loop is timed.
 * Portable C11: timespec_get works on Windows (UCRT), Linux and macOS.
 * Default mode prints one key=value line. `--history` prints `epoch,mse` for
 * epochs 0..200 (loss before each update, then the final MSE), not timed.
 *
 * Build:
 *   clang -O3 -o results/tmp/linear_regression_c benchmarks/c/linear_regression.c
 * (Windows: results/tmp/linear_regression_c.exe). Run it from the repo root.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    double x;
    double y;
} Point;

static unsigned long long now_ns(void) {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (unsigned long long)ts.tv_sec * 1000000000ULL + (unsigned long long)ts.tv_nsec;
}

static double mse(const Point *data, size_t n, double w, double b) {
    double total = 0.0;
    for (size_t i = 0; i < n; i++) {
        double err = w * data[i].x + b - data[i].y;
        total += err * err;
    }
    return total / (double)n;
}

static void print_history(const Point *data, size_t n, int epochs, double lr) {
    const double nf = (double)n;
    double w = 0.0;
    double b = 0.0;
    for (int epoch = 0; epoch <= epochs; epoch++) {
        printf("%d,%.17g\n", epoch, mse(data, n, w, b));
        if (epoch == epochs) {
            break;
        }
        double gw = 0.0;
        double gb = 0.0;
        for (size_t i = 0; i < n; i++) {
            double err = w * data[i].x + b - data[i].y;
            gw += err * data[i].x;
            gb += err;
        }
        w -= lr * (gw / nf);
        b -= lr * (gb / nf);
    }
}

int main(int argc, char **argv) {
    const size_t n = 100000;
    const int epochs = 200;
    const double lr = 0.5;

    Point *data = (Point *)malloc(n * sizeof(Point));
    if (data == NULL) {
        return 1;
    }
    for (size_t i = 0; i < n; i++) {
        double x = (double)i * 0.00002 - 1.0;
        data[i].x = x;
        data[i].y = 2.0 * x + 1.5;
    }

    if (argc > 1 && strcmp(argv[1], "--history") == 0) {
        print_history(data, n, epochs, lr);
        free(data);
        return 0;
    }

    const double nf = (double)n;
    unsigned long long t0 = now_ns();

    double w = 0.0;
    double b = 0.0;
    for (int epoch = 0; epoch < epochs; epoch++) {
        double gw = 0.0;
        double gb = 0.0;
        for (size_t i = 0; i < n; i++) {
            double err = w * data[i].x + b - data[i].y;
            gw += err * data[i].x;
            gb += err;
        }
        w -= lr * (gw / nf);
        b -= lr * (gb / nf);
    }

    unsigned long long t1 = now_ns();
    unsigned long long fit_ns = t1 - t0;

    double loss = mse(data, n, w, b);

    printf("lang=c n=%zu epochs=%d lr=%g w=%.17g b=%.17g mse=%.17g fit_ns=%llu\n",
           n, epochs, lr, w, b, loss, fit_ns);
    free(data);
    return 0;
}
