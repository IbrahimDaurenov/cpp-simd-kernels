#include "cov_avx2_detail.h"

using namespace std;

void rolling_cov_avx2_omp(const ReturnMatrix& returns, int window, vector<double>& output,
                          int first_window, int end_window) {
    const CovWindows windows = prepare_cov_output(returns, window, output, first_window, end_window);
    if (windows.count == 0) {
        return;
    }

    double* matrices = output.data();
    CovScratch scratch;  // Each worker allocates and reuses its own buffers.
    #pragma omp parallel for schedule(static) firstprivate(scratch)
    for (int w = 0; w < windows.count; ++w) {
        cov_avx2_window(returns, first_window + w, window, scratch,
                        matrices + w * windows.matrix_size);
    }
}
