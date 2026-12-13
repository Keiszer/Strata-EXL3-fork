// RDNA4 DFlash2 W4A8. The absolute-exponent table and v_perm technique follow
// strata-mxfp4-rdna kernel-tweaks, 28223b12e (MIT). This layout stages one
// 16-column tile per wave without a persistent dequantized weight copy.
#include "strata/kernels/dflash2_mxfp4.hpp"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <stdexcept>
#include <string>

namespace strata::kernels {
namespace {
using I2 = int __attribute__((ext_vector_type(2)));
using I4 = int __attribute__((ext_vector_type(4)));
using F8 = float __attribute__((ext_vector_type(8)));
constexpr int splits = 8;

#if defined(__gfx1200__) || defined(__gfx1201__)
// E2M1 magnitudes [0, .5, 1, 1.5, 2, 3, 4, 6] times 2^e as E4M3 bytes.
// The loader checks that e is in [-8,6], where this mapping is exact.
__constant__ unsigned mag[15][2] = {
    {0x03020100u, 0x0c080604u}, {0x06040200u, 0x14100c08u}, {0x0c080400u, 0x1c181410u},
    {0x14100800u, 0x24201c18u}, {0x1c181000u, 0x2c282420u}, {0x24201800u, 0x34302c28u},
    {0x2c282000u, 0x3c383430u}, {0x34302800u, 0x44403c38u}, {0x3c383000u, 0x4c484440u},
    {0x44403800u, 0x54504c48u}, {0x4c484000u, 0x5c585450u}, {0x54504800u, 0x64605c58u},
    {0x5c585000u, 0x6c686460u}, {0x64605800u, 0x74706c68u}, {0x6c686000u, 0x7c787470u}
};

__device__ float wave_max(float v) {
    for (int i = 16; i; i >>= 1) v = fmaxf(v, __shfl_xor(v, i, 32));
    return v;
}
#endif

__global__ void quantize(const float* input, int* packed, float* scales, int k) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    __shared__ float peaks[8];
    const int row = blockIdx.x, t = threadIdx.x;
    const float* x = input + row * k;
    float peak = 0;
    for (int i = t; i < k; i += 256) peak = fmaxf(peak, fabsf(x[i]));
    peak = wave_max(peak);
    if (t % 32 == 0) peaks[t / 32] = peak;
    __syncthreads();
    peak = wave_max(peaks[t % 8]);
    if (t == 0) scales[row] = peak / 448.f;
    const float inv = peak > 0 ? 448.f / peak : 0.f;
    for (int j = t; j < k / 4; j += 256) {
        const int i = j % 8, g = j / 8;
        auto value = [&](int c) { return fminf(448.f, fmaxf(-448.f, x[4 * j + c] * inv)); };
        int pair = __builtin_amdgcn_cvt_pk_fp8_f32(value(0), value(1), 0, false);
        int word = __builtin_amdgcn_cvt_pk_fp8_f32(value(2), value(3), pair, true);
        packed[4 * (g * 32 + row + 16 * ((i / 2) % 2)) + i % 2 + 2 * (i / 4)] = word;
    }
#else
    (void) input; (void) packed; (void) scales; (void) k;
#endif
}

#if defined(__gfx1200__) || defined(__gfx1201__)
__device__ int expand(unsigned codes, unsigned lo, unsigned hi) {
    return __builtin_amdgcn_perm(hi, lo, codes & 0x07070707u) | ((codes & 0x08080808u) << 4);
}
#endif

__global__ void project(Df2MxWeight a, Df2MxWeight b, const I4* x, float* partial, int blocks, int n, int rows) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int lane = threadIdx.x % 32;
    const int tile = blockIdx.x * 4 + threadIdx.x / 32;
    const int col = tile * 16 + lane % 16;
    const bool second = col >= n;
    const Df2MxWeight w = second ? b : a;
    const int base = (tile - (second ? n / 16 : 0)) * blocks;
    const int begin = blocks * blockIdx.y / splits, end = blocks * (blockIdx.y + 1) / splits;
    F8 acc = {};
    for (int g = begin; g < end; ++g) {
        I4 act = lane % 16 < rows ? x[g * 32 + lane] : I4{};
        unsigned e = w.scales[(base + g) * 16 + lane % 16] - 119;
        unsigned lo = mag[e][0], hi = mag[e][1];
        I2 packed = reinterpret_cast<const I2*>(w.codes)[(base + g) * 32 + lane];
        I2 w0 = {expand(packed.x, lo, hi), expand(unsigned(packed.x) >> 4, lo, hi)};
        I2 w1 = {expand(packed.y, lo, hi), expand(unsigned(packed.y) >> 4, lo, hi)};
        acc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(act.xy, w0, acc);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(act.zw, w1, acc);
    }
    const int width = gridDim.x * 64;
    if (lane < 16)
        for (int r = 0; r < rows; ++r) partial[(blockIdx.y * rows + r) * width + col] = acc[r];
#else
    (void) a; (void) b; (void) x; (void) partial; (void) blocks; (void) n; (void) rows;
#endif
}

__global__ void finish(const float* partial, const float* scales, float* ya, float* yb,
                       int n, int rows, bool swiglu) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    const int width = yb ? 2 * n : n;
    const int row = i / n, col = i % n;
    float a = 0, b = 0;
    #pragma unroll
    for (int s = 0; s < splits; ++s) {
        const int j = (s * rows + row) * width + col;
        a += partial[j];
        if (yb) b += partial[j + n];
    }
    a *= scales[row];
    b *= scales[row];
    ya[i] = swiglu ? a / (1.f + expf(-a)) * b : a;
    if (yb && !swiglu) yb[i] = b;
}
}  // namespace

bool df2_mx_available(int device) {
    hipDeviceProp_t p{};
    if (hipGetDeviceProperties(&p, device) != hipSuccess) return false;
    const std::string arch = std::string(p.gcnArchName).substr(0, 7);
    return (arch == "gfx1200" || arch == "gfx1201") && std::string(STRATA_HIP_ARCHS).find(arch) != std::string::npos;
}

void df2_mx_project(Df2MxWeight a, Df2MxWeight b, const float* x, float* ya, float* yb,
                    int rows, int k, int n, bool swiglu, float* scratch, void* stream) {
    if (rows <= 0 || k <= 0 || k > 12800 || k % 32 || n <= 0 || n > 7680 || n % 256 ||
        !a.codes || !a.scales || !scratch || !x || !ya || (yb && (!b.codes || !b.scales)) || (swiglu && !yb))
        throw std::invalid_argument("dflash2: invalid MXFP4 projection");
    auto cs = static_cast<hipStream_t>(stream);
    auto* packed = reinterpret_cast<I4*>(scratch + 8);
    float* partial = scratch + 8 + 16 * 12800 / 4;
    // The prompt ring can supply more than eight rows. Decode always fits in one tile.
    for (int start = 0; start < rows; start += 8) {
        const int m = std::min(8, rows - start);
        quantize<<<m, 256, 0, cs>>>(x + start * k, reinterpret_cast<int*>(packed), scratch, k);
        project<<<dim3((yb ? 2 : 1) * n / 64, splits), 128, 0, cs>>>(a, b, packed, partial, k / 32, n, m);
        finish<<<m * n / 256, 256, 0, cs>>>(partial, scratch, ya + start * n, yb ? yb + start * n : nullptr, n, m, swiglu);
    }
    const hipError_t status = hipGetLastError();
    if (status != hipSuccess) throw std::runtime_error(std::string("dflash2 MXFP4: ") + hipGetErrorString(status));
}
}  // namespace strata::kernels
