#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>

#include "cov_benchmark.h"

using namespace std;

using RollingCovFn = void (*)(const ReturnMatrix&, int, vector<double>&, int, int);

struct CovAlgorithm {
    const char* name;
    RollingCovFn estimate;
};

static const CovAlgorithm algorithms[] = {
    {"scalar", rolling_cov_scalar},
    {"avx2", rolling_cov_avx2},
    {"avx2_omp", rolling_cov_avx2_omp},
};
static const int ALGORITHM_COUNT = sizeof(algorithms) / sizeof(algorithms[0]);

static double max_abs_diff(const vector<double>& reference, const vector<double>& output) {
    if (reference.size() != output.size()) {
        return numeric_limits<double>::infinity();
    }
    double largest = 0.0;
    for (size_t i = 0; i < reference.size(); ++i) {
        const double diff = abs(reference[i] - output[i]);
        if (!isfinite(diff)) {
            return numeric_limits<double>::infinity();
        }
        largest = max(largest, diff);
    }
    return largest;
}

static bool warmup_and_verify(const ReturnMatrix& returns, int window, int batch_size,
                              vector<double>& output, double (&errors)[ALGORITHM_COUNT]) {
    const double MAX_DIFF = 1e-11;
    const int total = returns.days - window + 1;
    const size_t matrix_size = static_cast<size_t>(returns.assets) * returns.assets;
    vector<double> reference;
    for (int first = 0; first < total;) {
        const int end = first + min(batch_size, total - first);
        rolling_cov_scalar(returns, window, reference, first, end);
        if (reference.size() != (end - first) * matrix_size) {
            cerr << "Scalar returned an unexpected number of covariance entries\n";
            return false;
        }
        for (int i = 1; i < ALGORITHM_COUNT; ++i) {
            const CovAlgorithm& algo = algorithms[i];
            algo.estimate(returns, window, output, first, end);
            errors[i] = max(errors[i], max_abs_diff(reference, output));
            if (errors[i] > MAX_DIFF) {
                cerr << algo.name << " failed for " << returns.days << " days, "
                     << returns.assets << " assets, window " << window
                     << " (max diff " << errors[i] << ", limit " << MAX_DIFF << ")\n";
                return false;
            }
        }
        first = end;
    }
    return true;
}

static double median_ms(RollingCovFn estimate, const ReturnMatrix& returns, int window,
                        int batch_size, vector<double>& output) {
    const int TIMED_RUNS = 5;
    const int total = returns.days - window + 1;
    double samples[TIMED_RUNS];
    for (double& sample : samples) {
        const auto start = chrono::steady_clock::now();
        for (int first = 0; first < total;) {
            const int end = first + min(batch_size, total - first);
            estimate(returns, window, output, first, end);
            first = end;
        }
        const auto stop = chrono::steady_clock::now();
        sample = chrono::duration<double, milli>(stop - start).count();
    }
    sort(samples, samples + TIMED_RUNS);
    return samples[TIMED_RUNS / 2];
}

bool benchmark_cov(const ReturnMatrix& returns, int window, vector<CovBenchResult>& results) {
    const size_t BATCH_BYTES = 64 * 1024 * 1024;
    const size_t matrix_bytes = sizeof(double) * returns.assets * returns.assets;
    const int batch_size = static_cast<int>(max(size_t{1}, BATCH_BYTES / matrix_bytes));
    vector<double> output;
    double errors[ALGORITHM_COUNT]{};
    if (!warmup_and_verify(returns, window, batch_size, output, errors)) {
        return false;
    }

    // Count a multiply and add per observation for each upper-triangle dot product.
    const double flops = (returns.days - window + 1.0) * returns.assets *
                         (returns.assets + 1.0) * window;
    double scalar_ms = 0.0;
    for (int i = 0; i < ALGORITHM_COUNT; ++i) {
        const double ms = median_ms(algorithms[i].estimate, returns, window, batch_size, output);
        if (i == 0) {
            scalar_ms = ms;
        }
        results.push_back({algorithms[i].name, returns.days, returns.assets, window,
                           ms, flops / (ms * 1e6), scalar_ms / ms, errors[i]});
    }
    return true;
}
