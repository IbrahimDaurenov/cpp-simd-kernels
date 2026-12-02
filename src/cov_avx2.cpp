#include <immintrin.h>

#include "cov_avx2_detail.h"

using namespace std;

static __m256d accumulate_four(const double* a, const double* b, __m256d sum) {
    const __m256d left = _mm256_loadu_pd(a);   // Load four contiguous doubles, unaligned.
    const __m256d right = _mm256_loadu_pd(b);
    return _mm256_fmadd_pd(left, right, sum);  // Multiply and add independently in each lane.
}

static double dot_product(const double* a, const double* b, int window) {
    __m256d sum = _mm256_setzero_pd();  // Start all four lanes at zero.
    __m256d next = _mm256_setzero_pd();
    int t = 0;
    // Independent accumulators overlap the two FMA chains.
    for (; t <= window - 8; t += 8) {
        sum = accumulate_four(a + t, b + t, sum);
        next = accumulate_four(a + t + 4, b + t + 4, next);
    }
    if (t <= window - 4) {
        sum = accumulate_four(a + t, b + t, sum);
        t += 4;
    }

    double lanes[4];
    const __m256d combined = _mm256_add_pd(sum, next);  // Combine the two partial sums by lane.
    _mm256_storeu_pd(lanes, combined);                 // Store the lanes for scalar reduction.
    double dot = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    for (; t < window; ++t) {
        dot += a[t] * b[t];  // Handle the last one to three observations.
    }
    return dot;
}

void cov_avx2_window(const ReturnMatrix& returns, int first, int window,
                     CovScratch& scratch, double* matrix) {
    center_window(returns, first, window, scratch);
    const int assets = returns.assets;
    for (int i = 0; i < assets; ++i) {
        const double* a = scratch.centered.data() + static_cast<size_t>(i) * window;
        for (int j = i; j < assets; ++j) {
            const double* b = scratch.centered.data() + static_cast<size_t>(j) * window;
            const double covariance = dot_product(a, b, window) / (window - 1);
            matrix[static_cast<size_t>(i) * assets + j] = covariance;
            matrix[static_cast<size_t>(j) * assets + i] = covariance;
        }
    }
}

void rolling_cov_avx2(const ReturnMatrix& returns, int window, vector<double>& output,
                      int first_window, int end_window) {
    const CovWindows windows = prepare_cov_output(returns, window, output, first_window, end_window);
    CovScratch scratch;
    for (int w = 0; w < windows.count; ++w) {
        cov_avx2_window(returns, first_window + w, window, scratch,
                        output.data() + w * windows.matrix_size);
    }
}
