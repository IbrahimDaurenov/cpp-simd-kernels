#ifndef AVX2_DETAIL_H
#define AVX2_DETAIL_H

#include <immintrin.h>

#include "conv2d.h"

struct Avx2Weights {
    __m256 w[3][3];
};

Avx2Weights broadcast_weights(const Kernel3x3& kernel);
void conv2d_avx2_row(const Image& input, const Kernel3x3& kernel,
                    const Avx2Weights& weights, Image& output, int y);

#endif
