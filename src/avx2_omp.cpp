#include "avx2_detail.h"
#include "conv2d_detail.h"

using namespace std;

void conv2d_avx2_omp(const Image& input, const Kernel3x3& kernel, Image& output) {
    prepare_output(input, kernel, output);
    if (input.width < 3 || input.height < 3) {
        return;
    }
    const Avx2Weights weights = broadcast_weights(kernel);
    #pragma omp parallel for schedule(static)
    for (int y = 1; y < input.height - 1; ++y) {
        conv2d_avx2_row(input, kernel, weights, output, y);
    }
}
