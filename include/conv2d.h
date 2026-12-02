#ifndef CONV2D_H
#define CONV2D_H

#include <string>
#include <vector>

struct Image {
    int width;
    int height;
    std::vector<float> data;
};

struct Kernel3x3 {
    std::string name;
    float w[3][3];
};

struct BenchResult {
    std::string algo;
    int width;
    int height;
    double ms;
    double mpixels_per_sec;
    double speedup;
    float max_diff;
};

// Input has nonnegative dimensions and width * height row-major samples.
// Apply weights in image order, treating samples outside the image as zero.
// Input and output must be distinct. The output buffer is resized as needed.
void conv2d_scalar(const Image& input, const Kernel3x3& kernel, Image& output);
void conv2d_tiled(const Image& input, const Kernel3x3& kernel, Image& output);
void conv2d_avx2(const Image& input, const Kernel3x3& kernel, Image& output);
void conv2d_avx2_omp(const Image& input, const Kernel3x3& kernel, Image& output);

#endif
