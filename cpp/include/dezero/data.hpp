#ifndef DEZERO_DATA_HPP
#define DEZERO_DATA_HPP

#include <cstddef>
#include <utility>
#include <vector>

#include "dezero/tensor.hpp"

namespace dezero {

class Dataset {
public:
    virtual ~Dataset() = default;
    virtual size_t size() const = 0;
    virtual std::pair<Tensor, int> get(size_t index) const = 0;
};

class SpiralDataset final : public Dataset {
public:
    explicit SpiralDataset(size_t points_per_class = 100, unsigned seed = 1984);

    size_t size() const override;
    std::pair<Tensor, int> get(size_t index) const override;

private:
    std::vector<Tensor> xs_;
    std::vector<int> ts_;
};

struct Batch {
    Tensor x;
    std::vector<int> t;
};

class DataLoader {
public:
    DataLoader(const Dataset& dataset, size_t batch_size, bool shuffle, unsigned seed = 42);

    void reset();
    bool has_next() const;
    Batch next();

private:
    const Dataset& dataset_;
    size_t batch_size_;
    bool shuffle_;
    unsigned seed_;
    size_t cursor_{0};
    std::vector<size_t> index_;
};

}  // namespace dezero

#endif  // DEZERO_DATA_HPP
