#ifndef CONV2D_DETAIL_H
#define CONV2D_DETAIL_H

#include <cstddef>

#include "conv2d.h"

inline float convolve_pixel(const float* top, int stride, const float (&w)[3][3]) {
    float sum = 0.0f;
    for (int ky = 0; ky < 3; ++ky) {
        const float* row = top + static_cast<std::size_t>(ky) * stride;
        sum += row[0] * w[ky][0];
        sum += row[1] * w[ky][1];
        sum += row[2] * w[ky][2];
    }
    return sum;
}

inline float convolve_border(const Image& input, const Kernel3x3& kernel, int y, int x) {
    float sum = 0.0f;
    for (int ky = 0; ky < 3; ++ky) {
        const int row = y + (ky - 1);
        if (row < 0 || row >= input.height) {
            continue;
        }
        const std::size_t offset = static_cast<std::size_t>(row) * input.width;
        for (int kx = 0; kx < 3; ++kx) {
            const int col = x + (kx - 1);
            if (col >= 0 && col < input.width) {
                sum += input.data[offset + col] * kernel.w[ky][kx];
            }
        }
    }
    return sum;
}

inline void prepare_output(const Image& input, const Kernel3x3& kernel, Image& output) {
    const int width = input.width;
    const int height = input.height;
    output.width = width;
    output.height = height;
    output.data.resize(input.data.size());
    if (width == 0 || height == 0) {
        return;
    }

    for (int x = 0; x < width; ++x) {
        output.data[x] = convolve_border(input, kernel, 0, x);
    }
    if (height > 1) {
        const std::size_t bottom = static_cast<std::size_t>(height - 1) * width;
        for (int x = 0; x < width; ++x) {
            output.data[bottom + x] = convolve_border(input, kernel, height - 1, x);
        }
    }
    for (int y = 1; y < height - 1; ++y) {
        const std::size_t row = static_cast<std::size_t>(y) * width;
        output.data[row] = convolve_border(input, kernel, y, 0);
        if (width > 1) {
            const int right = width - 1;
            output.data[row + right] = convolve_border(input, kernel, y, right);
        }
    }
}

#endif
