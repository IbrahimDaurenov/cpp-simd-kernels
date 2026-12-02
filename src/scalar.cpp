#include "conv2d_detail.h"

using namespace std;

void conv2d_scalar(const Image& input, const Kernel3x3& kernel, Image& output) {
    prepare_output(input, kernel, output);
    const int width = input.width;
    for (int y = 1; y < input.height - 1; ++y) {
        const size_t row = static_cast<size_t>(y) * width;
        for (int x = 1; x < width - 1; ++x) {
            const float* top = input.data.data() + (row - width) + (x - 1);
            output.data[row + x] = convolve_pixel(top, width, kernel.w);
        }
    }
}
