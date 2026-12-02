#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>

#include "benchmark.h"

using namespace std;

BenchResult run_benchmark(const char* name, Conv2dFn convolve, const Image& input,
                          const Kernel3x3& kernel, Image& output) {
    const int TIMED_RUNS = 5;
    convolve(input, kernel, output);  // Warm up and size the output buffer.

    double samples[TIMED_RUNS];
    for (double& sample : samples) {
        const auto start = chrono::steady_clock::now();
        convolve(input, kernel, output);
        const auto stop = chrono::steady_clock::now();
        sample = chrono::duration<double, milli>(stop - start).count();
    }
    sort(samples, samples + TIMED_RUNS);
    const double ms = samples[TIMED_RUNS / 2];
    const double mpixels_per_sec = input.data.size() / (ms * 1000.0);
    return {name, input.width, input.height, ms, mpixels_per_sec, 1.0, 0.0f};
}

float max_abs_diff(const Image& reference, const Image& output) {
    if (reference.width != output.width || reference.height != output.height ||
        reference.data.size() != output.data.size()) {
        return numeric_limits<float>::infinity();
    }

    float largest = 0.0f;
    for (size_t i = 0; i < reference.data.size(); ++i) {
        const float diff = abs(reference.data[i] - output.data[i]);
        if (!isfinite(diff)) {
            return numeric_limits<float>::infinity();
        }
        largest = max(largest, diff);
    }
    return largest;
}

bool save_results(const vector<BenchmarkEntry>& entries) {
    error_code error;
    filesystem::create_directories("benchmarks", error);
    if (error) {
        return false;
    }

    ofstream file("benchmarks/results.json");
    if (!file) {
        return false;
    }
    file << setprecision(9) << "[\n";
    for (size_t i = 0; i < entries.size(); ++i) {
        const BenchmarkEntry& entry = entries[i];
        const BenchResult& r = entry.result;
        file << "  {\"kernel\": \"" << entry.kernel << "\", \"algo\": \"" << r.algo
             << "\", \"width\": " << r.width << ", \"height\": " << r.height << ",\n"
             << "   \"ms\": " << r.ms << ", \"mpixels_per_sec\": " << r.mpixels_per_sec
             << ", \"speedup\": " << r.speedup << ", \"max_diff\": " << r.max_diff
             << '}' << (i + 1 < entries.size() ? ",\n" : "\n");
    }
    file << "]\n";
    file.close();
    return static_cast<bool>(file);
}
