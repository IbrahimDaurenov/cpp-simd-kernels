#ifndef COV_DETAIL_H
#define COV_DETAIL_H

#include <algorithm>
#include <cstddef>
#include <stdexcept>

#include "cov.h"

struct CovWindows {
    int count;
    std::size_t matrix_size;
};

struct CovScratch {
    std::vector<double> means;
    std::vector<double> centered;
};

inline CovWindows prepare_cov_output(const ReturnMatrix& returns, int window,
                                     std::vector<double>& output, int first, int end) {
    if (window < 2 || window > returns.days || returns.assets <= 0) {
        output.clear();
        return {};
    }
    const int total = returns.days - window + 1;
    const int last = end == -1 ? total : std::min(end, total);
    if (first < 0 || first >= last) {
        output.clear();
        return {};
    }

    const int count = last - first;
    const std::size_t assets = returns.assets;
    if (assets > output.max_size() / assets ||
        static_cast<std::size_t>(count) > output.max_size() / (assets * assets)) {
        throw std::length_error("Rolling covariance output is too large");
    }
    const std::size_t matrix_size = assets * assets;
    output.resize(count * matrix_size);
    return {count, matrix_size};
}

inline void center_window(const ReturnMatrix& returns, int first, int window, CovScratch& scratch) {
    const int assets = returns.assets;
    const double* start = returns.data.data() + static_cast<std::size_t>(first) * assets;
    scratch.means.assign(assets, 0.0);
    scratch.centered.resize(static_cast<std::size_t>(assets) * window);

    for (int t = 0; t < window; ++t) {
        const double* row = start + static_cast<std::size_t>(t) * assets;
        for (int asset = 0; asset < assets; ++asset) {
            scratch.means[asset] += row[asset];
        }
    }
    for (int asset = 0; asset < assets; ++asset) {
        const double mean = scratch.means[asset] / window;
        double* series = scratch.centered.data() + static_cast<std::size_t>(asset) * window;
        for (int t = 0; t < window; ++t) {
            series[t] = start[static_cast<std::size_t>(t) * assets + asset] - mean;
        }
    }
}

#endif
