#ifndef COV_H
#define COV_H

#include <string>
#include <vector>

struct ReturnMatrix {
    int days;
    int assets;
    std::vector<double> data;  // Row-major samples at day * assets + asset.
};

struct CovBenchResult {
    std::string algo;
    int days;
    int assets;
    int window;
    double ms;
    double gflops;
    double speedup;
    double max_diff;
};

// Compute sample covariances (divide by window - 1) for consecutive starts
// in [first_window, end_window). By default include all days - window + 1 starts.
// Output holds one row-major assets x assets matrix per start, in order.
// Input data must contain days * assets samples and must be distinct from output.
// Invalid window lengths or empty ranges produce an empty output.
void rolling_cov_scalar(const ReturnMatrix& returns, int window, std::vector<double>& output,
                        int first_window = 0, int end_window = -1);
void rolling_cov_avx2(const ReturnMatrix& returns, int window, std::vector<double>& output,
                      int first_window = 0, int end_window = -1);
void rolling_cov_avx2_omp(const ReturnMatrix& returns, int window, std::vector<double>& output,
                          int first_window = 0, int end_window = -1);

#endif
