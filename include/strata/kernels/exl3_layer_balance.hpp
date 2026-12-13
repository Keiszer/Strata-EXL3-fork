// Host-only allocation policy for a fixed number of interchangeable expert slots.
#pragma once
#include <algorithm>
#include <array>
#include <bitset>
#include <cstdint>

namespace strata::kernels {

class Exl3LayerBalance {
public:
    static constexpr int max_layers = 48;
    static constexpr int max_experts = 512;
    using Counts = std::array<int, max_layers>;

    explicit Exl3LayerBalance(bool window_frequency = false) : window_frequency_(window_frequency) {}

    // At the start of a new forward all earlier layers have drained. Count distinct
    // experts over two consecutive epochs, including all speculative rows actually run.
    bool due(int layer) const { return layer == 0 && rows_ >= (window_frequency_ ? 24 : 32); }
    void observe(int layer, const int32_t* ids, int rows, int k) {
        if (layer == 0) rows_ += rows;
        for (int i = 0; i < rows * k; ++i)
            if ((unsigned) ids[i] < max_experts) recent_[layer].set(ids[i]);
    }

    Counts targets(int layers, int average, int floor, int ceiling, const Counts& current) {
        Counts next{};
        int total = 0;
        for (int l = 0; l < layers; ++l) {
            next[l] = (int) (previous_[l] | recent_[l]).count();
            total += next[l];
            previous_[l] = recent_[l];
            recent_[l].reset();
        }
        rows_ = 0;
        // Dampen short-lived changes by moving halfway to the measured working
        // set plus an equal share of the remaining space. Keep the total number of slots fixed.
        const int mean = total / layers;
        int left = average * layers;
        for (int l = 0; l < layers; ++l) {
            // The shorter epoch observes fewer distinct IDs. Scale the deviation
            // from the mean by 5/4 before the usual half-step toward the target.
            const int delta = next[l] - mean;
            const int budget = current[l] + average;
            next[l] = std::clamp(window_frequency_ ? (4 * budget + 5 * delta) / 8
                                                   : (budget + delta) / 2, floor, ceiling);
            left -= next[l];
        }
        while (left) {
            const int step = left > 0 ? 1 : -1;
            for (int l = 0; l < layers && left; ++l) {
                if (next[l] + step < floor || next[l] + step > ceiling) continue;
                next[l] += step;
                left -= step;
            }
        }
        return next;
    }

    // Relocate physical slot references only. If all slots are occupied, recycle
    // the LRU slot and remap the old tail's expert into its index. The recipient
    // admits a new expert into the empty slot on a later miss.
    template<class Layer>
    static void transfer(Layer& from, Layer& to) {
        const int tail = from.cap - 1;
        int slot = tail;
        if (from.filled == from.cap) {
            slot = (int) (std::min_element(from.tick.begin(), from.tick.end()) - from.tick.begin());
            int evicted = -1;
            for (auto& [id, index] : from.at) {
                if (index == slot) evicted = id;
                else if (index == tail) index = slot;
            }
            from.at.erase(evicted);
            --from.filled;
        }
        auto move = [slot](auto& src, auto& dst) {
            dst.push_back(src[slot]);
            src[slot] = src.back();
            src.pop_back();
        };
        move(from.g, to.g); move(from.u, to.u); move(from.d, to.d);
        move(from.gm, to.gm); move(from.um, to.um); move(from.dm, to.dm);
        if (!from.used.empty()) move(from.used, to.used);
        move(from.tick, to.tick);
        to.tick.back() = 0;
        --from.cap;
        ++to.cap;
    }

private:
    bool window_frequency_;
    std::array<std::bitset<max_experts>, max_layers> previous_{}, recent_{};
    int rows_ = 0;
};

}  // namespace strata::kernels
