#pragma once

namespace strata::kernels {
// HIP only. For ordinary row-major GGML Q8_0 blocks, never split planes.
bool q8_half_available(int device);
void q8_half_gemv(const void* weights, const float* x, float* y, int k, int n, void* stream);
} // namespace strata::kernels
