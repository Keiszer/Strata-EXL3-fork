// Exercise the RDNA4 W4A8 kernels against a scalar reference. No model needed.
#include "strata/kernels/dflash2_mxfp4.hpp"
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {
void check(hipError_t e) {
    if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
}
template<typename T> struct Device {
    T* ptr = nullptr;
    explicit Device(size_t n) { check(hipMalloc((void**) &ptr, n * sizeof(T))); }
    ~Device() { (void) hipFree(ptr); }
    void upload(const std::vector<T>& v) { check(hipMemcpy(ptr, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice)); }
    void read(std::vector<T>& v) { check(hipMemcpy(v.data(), ptr, v.size() * sizeof(T), hipMemcpyDeviceToHost)); }
};

constexpr int rows = 13, k = 512, n = 256;
struct Matrix {
    Device<uint8_t> codes{k * n / 2}, scales{k * n / 32};
    std::vector<float> values = std::vector<float>(k * n);
    explicit Matrix(unsigned seed) {
        std::vector<uint8_t> packed(k * n / 2), exps(k * n / 32);
        const float levels[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < k; ++i) {
                const int group = j / 16 * (k / 32) + i / 32;
                const int lane = j % 16 + (i / 8 % 2) * 16;
                const int e = (j + i / 32) % 15 - 8;
                seed = 1664525 * seed + 1013904223;
                const unsigned code = seed >> 28;
                const int byte = i % 4 + i / 16 % 2 * 4;
                packed[(group * 32 + lane) * 8 + byte] |= code << (i / 4 % 2 * 4);
                exps[group * 16 + j % 16] = e + 127;
                values[j * k + i] = std::ldexp((code & 8 ? -1 : 1) * levels[code & 7], e);
            }
        }
        codes.upload(packed);
        scales.upload(exps);
    }
    strata::kernels::Df2MxWeight weight() const { return {codes.ptr, scales.ptr}; }
    float dot(int col, const float* x) const {
        double sum = 0;
        for (int i = 0; i < k; ++i) sum += (double) x[i] * values[col * k + i];
        return (float) sum;
    }
};

void verify(float value, float ref) {
    if (!std::isfinite(value) || std::abs(value - ref) > 1e-5f * (1.f + std::abs(ref))) {
        std::fprintf(stderr, "got %.9g, expected %.9g\n", value, ref);
        throw std::runtime_error("DFlash2 MXFP4 mismatch");
    }
}

void exercise() {
    using namespace strata::kernels;
    Matrix a(92), b(33);
    Device<float> x(rows * k), y(rows * n), z(rows * n), scratch(kDf2MxScratchFloats);
    std::vector<float> input(rows * k), ya(rows * n), yb(rows * n);
    // Row zero exercises zero amax. All remaining inputs map exactly to E4M3.
    for (int r = 1; r < rows; ++r) {
        const float scale = std::ldexp(1.f, -13 - r % 4);
        for (int i = 0; i < k; ++i) input[r * k + i] = scale * ((i + r * 3) % 15 - 7);
        input[r * k + r] = 448 * scale;
    }
    x.upload(input);
    for (int m : {1, 2, 3, 4, 5, 6, 7, 8, rows}) {
        for (int mode = 0; mode < 3; ++mode) {
            df2_mx_project(a.weight(), mode ? b.weight() : Df2MxWeight{}, x.ptr, y.ptr, mode ? z.ptr : nullptr,
                           m, k, n, mode == 2, scratch.ptr, nullptr);
            y.read(ya);
            if (mode == 1) z.read(yb);
            for (int i = 0; i < m * n; ++i) {
                const float* row = input.data() + (i / n) * k;
                const float av = a.dot(i % n, row), bv = b.dot(i % n, row);
                verify(ya[i], mode == 2 ? av / (1.f + std::exp(-av)) * bv : av);
                if (mode == 1) verify(yb[i], bv);
            }
        }
    }
}
}  // namespace

int main() {
    if (!strata::kernels::df2_mx_available(0)) return 77;
    try {
        exercise();
        std::puts("DFlash2 MXFP4 single, paired and SwiGLU projections passed");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
