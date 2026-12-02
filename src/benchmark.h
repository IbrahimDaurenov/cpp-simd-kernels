#ifndef BENCHMARK_H
#define BENCHMARK_H

#include "conv2d.h"

using Conv2dFn = void (*)(const Image&, const Kernel3x3&, Image&);

struct BenchmarkEntry {
    std::string kernel;
    BenchResult result;
};

BenchResult run_benchmark(const char* name, Conv2dFn convolve, const Image& input,
                          const Kernel3x3& kernel, Image& output);
float max_abs_diff(const Image& reference, const Image& output);
bool save_results(const std::vector<BenchmarkEntry>& entries);

#endif
