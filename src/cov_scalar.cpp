#include "cov_detail.h"

using namespace std;

void rolling_cov_scalar(const ReturnMatrix& returns, int window, vector<double>& output,
                        int first_window, int end_window) {
    const CovWindows windows = prepare_cov_output(returns, window, output, first_window, end_window);
    const int assets = returns.assets;
    CovScratch scratch;
    for (int w = 0; w < windows.count; ++w) {
        center_window(returns, first_window + w, window, scratch);
        double* matrix = output.data() + w * windows.matrix_size;
        for (int i = 0; i < assets; ++i) {
            const double* a = scratch.centered.data() + static_cast<size_t>(i) * window;
            for (int j = i; j < assets; ++j) {
                const double* b = scratch.centered.data() + static_cast<size_t>(j) * window;
                double sum = 0.0;
                for (int t = 0; t < window; ++t) {
                    sum += a[t] * b[t];
                }
                const double covariance = sum / (window - 1);
                matrix[static_cast<size_t>(i) * assets + j] = covariance;
                matrix[static_cast<size_t>(j) * assets + i] = covariance;
            }
        }
    }
}
