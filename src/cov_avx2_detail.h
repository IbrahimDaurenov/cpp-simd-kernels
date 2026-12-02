#ifndef COV_AVX2_DETAIL_H
#define COV_AVX2_DETAIL_H

#include "cov_detail.h"

void cov_avx2_window(const ReturnMatrix& returns, int first, int window,
                     CovScratch& scratch, double* matrix);

#endif
