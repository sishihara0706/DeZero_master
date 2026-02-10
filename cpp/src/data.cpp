#include "dezero/data.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <stdexcept>

namespace dezero {

SpiralDataset::SpiralDataset(size_t points_per_class, unsigned seed) {
    const size_t cls_num = 3;
    std::mt19937 gen(seed);
    std::normal_distribution<float> noise(0.0f, 0.2f);
    xs_.reserve(points_per_class * cls_num);
    ts_.reserve(points_per_class * cls_num);
    for (size_t cls = 0; cls < cls_num; ++cls) {
        for (size_t i = 0; i < points_per_class; ++i) {
            const float rate = static_cast<float>(i) / static_cast<float>(points_per_class);
            const float radius = rate;
            const float theta = static_cast<float>(cls) * 4.0f + 4.0f * rate + noise(gen);
            Tensor x({2}, 0.0f);
            x.at(0) = radius * std::sin(theta);
            x.at(1) = radius * std::cos(theta);
            xs_.push_back(x);
            ts_.push_back(static_cast<int>(cls));
        }
    }
}

size_t SpiralDataset::size() const {
    return xs_.size();
}

std::pair<Tensor, int> SpiralDataset::get(size_t index) const {
    return {xs_.at(index), ts_.at(index)};
}

DataLoader::DataLoader(const Dataset& dataset, size_t batch_size, bool shuffle, unsigned seed)
    : dataset_(dataset), batch_size_(batch_size), shuffle_(shuffle), seed_(seed) {
    reset();
}

void DataLoader::reset() {
    cursor_ = 0;
    index_.resize(dataset_.size());
    std::iota(index_.begin(), index_.end(), 0);
    if (shuffle_) {
        std::mt19937 gen(seed_);
        std::shuffle(index_.begin(), index_.end(), gen);
    }
}

bool DataLoader::has_next() const {
    return cursor_ < dataset_.size();
}

Batch DataLoader::next() {
    if (!has_next()) throw std::runtime_error("DataLoader::next called with no remaining batch");
    const size_t end = std::min(cursor_ + batch_size_, dataset_.size());
    const size_t n = end - cursor_;

    Batch batch{Tensor({n, 2}, 0.0f), std::vector<int>(n)};
    for (size_t i = 0; i < n; ++i) {
        const auto [x, t] = dataset_.get(index_.at(cursor_ + i));
        batch.x.at(i, 0) = x.at(0);
        batch.x.at(i, 1) = x.at(1);
        batch.t.at(i) = t;
    }
    cursor_ = end;
    return batch;
}

}  // namespace dezero
