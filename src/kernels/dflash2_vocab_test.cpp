// No checkpoint required. Compare an odd, noncontiguous subset against the
// original Q8_0 projection and check the top-16 in the original ID space.
#include "strata/kernels/dflash2.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
void check(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
template<class T> struct Buffer {
    T* p = nullptr;
    explicit Buffer(size_t n) { check(cudaMalloc((void**) &p, n * sizeof(T))); }
    ~Buffer() { if (p) (void) cudaFree(p); }
    void put(const std::vector<T>& v) { check(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); }
    void get(std::vector<T>& v) { check(cudaMemcpy(v.data(), p, v.size() * sizeof(T), cudaMemcpyDeviceToHost)); }
};

void exercise(cudaStream_t stream) {
    using namespace strata::kernels;
    constexpr int width = 2560, rows = 8192, count = 2731, cols = 7;
    std::mt19937 rng(128);
    std::vector<uint8_t> w(rows * (width / 32) * 34);
    for (size_t i = 0; i < w.size(); i += 34) {
        w[i] = 0; w[i + 1] = 0x20; // FP16 scale
        for (int j = 2; j < 34; ++j) w[i + j] = (uint8_t) rng();
    }
    std::vector<float> x(width * cols);
    for (auto& a : x) a = float(int(rng() % 2048) - 1024) / 1024;
    std::vector<int32_t> ids(count);
    for (int i = 0; i < count; ++i) ids[i] = i * 3;
    ids.back() = rows - 1;
    Buffer<uint8_t> weights(w.size()), xq(native_q8_1_bytes(width, cols));
    Buffer<float> input(x.size()), full(rows * cols), subset(count * cols), values(kDf2TopK * cols);
    Buffer<int32_t> map(count), tokens(kDf2TopK * cols);
    Buffer<uint32_t> scratch(2 * cols * kDf2TopK * kDf2TopBlocks);
    weights.put(w); input.put(x); map.put(ids);
    native_quantize_q8_1(input.p, xq.p, width, cols, stream);
    for (int n = 1; n <= cols; ++n) {
        native_q8_0_mmvq(weights.p, xq.p, full.p, width, rows, n, stream);
        native_q8_0_mmvq_indexed(weights.p, xq.p, map.p, subset.p, width, count, n, stream);
        df2_topk(subset.p, count, map.p, n, scratch.p, values.p, tokens.p, stream);
        check(cudaStreamSynchronize(stream));
        std::vector<float> reference(n * rows), logits(n * count), top(n * kDf2TopK);
        std::vector<int32_t> picked(n * kDf2TopK);
        full.get(reference); subset.get(logits); tokens.get(picked); values.get(top);
        for (int col = 0; col < n; ++col) {
            auto* row = reference.data() + col * rows;
            for (int i = 0; i < count; ++i)
                if (std::memcmp(row + ids[i], &logits[col * count + i], sizeof(float)))
                    throw std::runtime_error("selected row differs from the full head");
            auto sorted = ids;
            std::partial_sort(sorted.begin(), sorted.begin() + kDf2TopK, sorted.end(),
                [&](int a, int b) { return row[a] == row[b] ? a < b : row[a] > row[b]; });
            for (int i = 0; i < kDf2TopK; ++i) {
                const int pos = col * kDf2TopK + i;
                if (picked[pos] != sorted[i] || top[pos] != row[sorted[i]])
                    throw std::runtime_error("top-k token map mismatch");
            }
        }
    }
}
} // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n < 1) return 77;
    try {
        cudaStream_t stream = nullptr;
        check(cudaStreamCreate(&stream));
        exercise(stream);
        check(cudaStreamDestroy(stream));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    return 0;
}
