#include <iomanip>
#include <iostream>
#include <omp.h>

#include "benchmark.h"

using namespace std;

static Image make_image(int width, int height) {
    Image image{width, height, vector<float>(static_cast<size_t>(width) * height)};
    for (int y = 0; y < height; ++y) {
        const size_t row = static_cast<size_t>(y) * width;
        for (int x = 0; x < width; ++x) {
            const int checker = (x / 32 + y / 24) % 2;
            const int texture = (17 * x + 29 * y) % 97;
            const float edge = x >= width / 2 ? 0.35f : 0.0f;
            image.data[row + x] = 0.30f * checker + 0.30f * texture / 96.0f + edge;
        }
    }
    return image;
}

static void print_header() {
    cout << "OpenMP max threads: " << omp_get_max_threads() << '\n';
    cout << left << setw(16) << "Kernel" << setw(12) << "Image"
         << setw(12) << "Algorithm" << right << setw(11) << "Median ms"
         << setw(13) << "MPix/s" << setw(11) << "Speedup"
         << setw(14) << "Max abs diff" << '\n';
}

static void print_result(const BenchmarkEntry& entry) {
    const BenchResult& r = entry.result;
    const string size = to_string(r.width) + "x" + to_string(r.height);
    cout << left << setw(16) << entry.kernel << setw(12) << size << setw(12) << r.algo
         << right << fixed << setprecision(3) << setw(11) << r.ms
         << setprecision(1) << setw(13) << r.mpixels_per_sec
         << setprecision(2) << setw(10) << r.speedup << 'x'
         << scientific << setw(14) << r.max_diff << '\n';
}

int main() {
    const float MAX_DIFF = 1e-4f;
    const int sizes[][2] = {{512, 512}, {1920, 1080}, {3840, 2160}};
    const Kernel3x3 kernels[] = {
        {"sobel_x", {{-1, 0, 1}, {-2, 0, 2}, {-1, 0, 1}}},
        {"gaussian_blur", {{1.0f / 16, 2.0f / 16, 1.0f / 16},
                           {2.0f / 16, 4.0f / 16, 2.0f / 16},
                           {1.0f / 16, 2.0f / 16, 1.0f / 16}}},
        {"sharpen", {{0, -1, 0}, {-1, 5, -1}, {0, -1, 0}}},
    };
    const struct {
        const char* name;
        Conv2dFn convolve;
    } variants[] = {{"tiled", conv2d_tiled}, {"avx2", conv2d_avx2},
                    {"avx2_omp", conv2d_avx2_omp}};

    vector<BenchmarkEntry> entries;
    print_header();
    for (const auto& size : sizes) {
        const Image input = make_image(size[0], size[1]);
        Image reference{};
        Image output{};
        for (const Kernel3x3& kernel : kernels) {
            const BenchResult scalar = run_benchmark("scalar", conv2d_scalar, input,
                                                     kernel, reference);
            entries.push_back({kernel.name, scalar});
            print_result(entries.back());
            for (const auto& variant : variants) {
                BenchResult result = run_benchmark(variant.name, variant.convolve, input,
                                                   kernel, output);
                result.speedup = scalar.ms / result.ms;
                result.max_diff = max_abs_diff(reference, output);
                if (result.max_diff > MAX_DIFF) {
                    cerr << result.algo << " failed for " << kernel.name << " on "
                         << input.width << 'x' << input.height << " (max abs diff "
                         << result.max_diff << ", limit " << MAX_DIFF << ")\n";
                    return 1;
                }
                entries.push_back({kernel.name, result});
                print_result(entries.back());
            }
        }
    }

    if (!save_results(entries)) {
        cerr << "Could not write benchmarks/results.json\n";
        return 1;
    }
    return 0;
}
