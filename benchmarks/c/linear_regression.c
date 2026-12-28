/* C baseline for the linear-regression gradient-descent benchmark.
 * Same dataset, update rule and hyperparameters as
 * benchmarks/blood/linear_regression/main.blood. Only the fit loop is timed.
 *
 * Build (from the wrapper environment, so clang is on PATH):
 *   clang -O3 -o results/tmp/linear_regression_c.exe benchmarks/c/linear_regression.c
 * Run:
 *   results/tmp/linear_regression_c.exe
 */
#include <stdio.h>
#include <stdlib.h>
#include <windows.h>

typedef struct {
    double x;
    double y;
} Point;

int main(void) {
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

    LARGE_INTEGER freq;
    LARGE_INTEGER t0;
    LARGE_INTEGER t1;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&t0);

    double w = 0.0;
    double b = 0.0;
    const double nf = (double)n;
    for (int epoch = 0; epoch < epochs; epoch++) {
        double gw = 0.0;
        double gb = 0.0;
        for (size_t i = 0; i < n; i++) {
            double err = w * data[i].x + b - data[i].y;
            gw += err * data[i].x;
            gb += err;
        }
        w -= lr * gw / nf;
        b -= lr * gb / nf;
    }

    QueryPerformanceCounter(&t1);
    unsigned long long fit_ns =
        (unsigned long long)((t1.QuadPart - t0.QuadPart) * 1000000000ULL / freq.QuadPart);

    double total = 0.0;
    for (size_t i = 0; i < n; i++) {
        double err = w * data[i].x + b - data[i].y;
        total += err * err;
    }
    double loss = total / nf;

    printf("lang=c n=%zu epochs=%d lr=%g w=%.17g b=%.17g mse=%.17g fit_ns=%llu\n",
           n, epochs, lr, w, b, loss, fit_ns);
    free(data);
    return 0;
}
