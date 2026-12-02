#ifndef COV_BENCHMARK_H
#define COV_BENCHMARK_H

#include "cov.h"

bool benchmark_cov(const ReturnMatrix& returns, int window, std::vector<CovBenchResult>& results);

#endif
