#pragma once
#include <cstddef>
#include <cstdint>

namespace strata::kernels {

// Packed by tools/dflash2_mxfp4.py. One E8M0 exponent per 32 input channels.
struct Df2MxWeight {
    const uint8_t* codes = nullptr;
    const uint8_t* scales = nullptr;
};

// One stream per drafter. Up to 8 rows, 8 K splits, two 7680-wide projections.
// The activation fragment buffer has 16 rows including unused WMMA lanes.
constexpr size_t kDf2MxScratchFloats = 8 + 16 * 12800 / 4 + 8 * 8 * 2 * 7680;
bool df2_mx_available(int device);
void df2_mx_project(Df2MxWeight a, Df2MxWeight b, const float* x, float* ya, float* yb,
                    int rows, int k, int n, bool swiglu, float* scratch, void* stream);

}  // namespace strata::kernels
