#include <algorithm>

#include "conv2d_detail.h"

using namespace std;

void conv2d_tiled(const Image& input, const Kernel3x3& kernel, Image& output) {
    const int TILE_W = 256;
    const int TILE_H = 32;

    prepare_output(input, kernel, output);
    const int width = input.width;
    const int right = width - 1;
    const int bottom = input.height - 1;
    for (int y0 = 1; y0 < bottom;) {
        const int y_end = y0 + min(TILE_H, bottom - y0);
        for (int x0 = 1; x0 < right;) {
            const int x_end = x0 + min(TILE_W, right - x0);
            for (int y = y0; y < y_end; ++y) {
                const size_t row = static_cast<size_t>(y) * width;
                for (int x = x0; x < x_end; ++x) {
                    const float* top = input.data.data() + (row - width) + (x - 1);
                    output.data[row + x] = convolve_pixel(top, width, kernel.w);
                }
            }
            x0 = x_end;
        }
        y0 = y_end;
    }
}
