// Single-token RDNA4 Q8_0 GEMV. Narrow activations in registers, skip the Q8_1 scratch.
#include "strata/kernels/q8_half.hpp"
#include <hip/hip_runtime.h>
#include <stdexcept>
#include <string>

namespace strata::kernels {
namespace {
#if defined(__gfx1200__) || defined(__gfx1201__)
using H2 = _Float16 __attribute__((ext_vector_type(2)));
using V4 = float __attribute__((ext_vector_type(4)));

// Map signed codes to half mantissas in [1024,1279], then remove the bias.
__device__ inline H2 pair8(unsigned a, unsigned sel) {
    unsigned bits = __builtin_amdgcn_perm(0x64646464u, a ^ 0x80808080u, sel);
    return __builtin_bit_cast(H2, bits) - (_Float16)1152;
}
#endif

__global__ void project(const unsigned short* __restrict__ w, const float* __restrict__ x,
                        float* __restrict__ out, int k) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int row = blockIdx.x * 4 + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    float sum = 0;
    for (int col = lane * 16; col < k; col += 512) {
        // Two lanes share one 34-byte block. Only two-byte alignment is guaranteed.
        const auto* block = w + (row * (k / 32) + col / 32) * 17;
        const float scale = __builtin_bit_cast(_Float16, block[0]);
        unsigned code[4];
        __builtin_memcpy(code, block + 1 + (lane & 1) * 8, sizeof(code));
        float dot = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            V4 f;
            __builtin_memcpy(&f, x + col + 4*j, sizeof(f));
            const H2 lo = __builtin_convertvector(f.xy, H2);
            const H2 hi = __builtin_convertvector(f.zw, H2);
            dot = __builtin_amdgcn_fdot2(pair8(code[j], 0x04010400u), lo, dot, false);
            dot = __builtin_amdgcn_fdot2(pair8(code[j], 0x04030402u), hi, dot, false);
        }
        sum += dot * scale;
    }
    for (int i = 16; i; i >>= 1) sum += __shfl_xor(sum, i, 32);
    if (!lane) out[row] = sum;
#else
    (void)w; (void)x; (void)out; (void)k;
#endif
}
} // namespace

bool q8_half_available(int device) {
    hipDeviceProp_t p{};
    if (hipGetDeviceProperties(&p, device) != hipSuccess) return false;
    const std::string arch = std::string(p.gcnArchName).substr(0, 7);
    return (arch == "gfx1200" || arch == "gfx1201") && std::string(STRATA_HIP_ARCHS).find(arch) != std::string::npos;
}

void q8_half_gemv(const void* weights, const float* x, float* y, int k, int n, void* stream) {
    if (k <= 0 || n <= 0 || k % 32 || n % 4 || !weights || !x || !y || !stream)
        throw std::invalid_argument("invalid Q8_0 x FP16 GEMV");
    project<<<n/4, 128, 0, static_cast<hipStream_t>(stream)>>>(
        static_cast<const unsigned short*>(weights), x, y, k);
    const auto status = hipGetLastError();
    if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
}
} // namespace strata::kernels
