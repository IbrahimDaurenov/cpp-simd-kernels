#include "avx2_detail.h"
#include "conv2d_detail.h"

using namespace std;

Avx2Weights broadcast_weights(const Kernel3x3& kernel) {
    Avx2Weights weights;
    for (int ky = 0; ky < 3; ++ky) {
        for (int kx = 0; kx < 3; ++kx) {
            // Broadcast each of the nine coefficients to all eight output lanes.
            weights.w[ky][kx] = _mm256_set1_ps(kernel.w[ky][kx]);
        }
    }
    return weights;
}

void conv2d_avx2_row(const Image& input, const Kernel3x3& kernel,
                    const Avx2Weights& weights, Image& output, int y) {
    const int width = input.width;
    const size_t row = static_cast<size_t>(y) * width;
    const float* top = input.data.data() + (row - width);
    float* out = output.data.data() + row;

    int x = 1;
    for (; x <= width - 9; x += 8) {
        __m256 sum = _mm256_setzero_ps();  // Start eight independent sums at zero.
        for (int ky = 0; ky < 3; ++ky) {
            // Visit the top, middle and bottom rows. Load eight neighbors at
            // each of the left, center and right offsets in the current row.
            const float* src = top + static_cast<size_t>(ky) * width + (x - 1);
            const __m256 left = _mm256_loadu_ps(src);        // Loads need no alignment.
            const __m256 center = _mm256_loadu_ps(src + 1);
            const __m256 right = _mm256_loadu_ps(src + 2);
            sum = _mm256_fmadd_ps(left, weights.w[ky][0], sum);  // Multiply and add per lane.
            sum = _mm256_fmadd_ps(center, weights.w[ky][1], sum);
            sum = _mm256_fmadd_ps(right, weights.w[ky][2], sum);
        }
        _mm256_storeu_ps(out + x, sum);  // Write eight contiguous output pixels.
    }
    for (; x < width - 1; ++x) {
        out[x] = convolve_pixel(top + (x - 1), width, kernel.w);
    }
}

void conv2d_avx2(const Image& input, const Kernel3x3& kernel, Image& output) {
    prepare_output(input, kernel, output);
    if (input.width < 3 || input.height < 3) {
        return;
    }
    const Avx2Weights weights = broadcast_weights(kernel);
    for (int y = 1; y < input.height - 1; ++y) {
        conv2d_avx2_row(input, kernel, weights, output, y);
    }
}
