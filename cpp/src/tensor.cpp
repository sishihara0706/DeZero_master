#include "dezero/tensor.hpp"

#include <cmath>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>

namespace dezero {
namespace {

size_t numel(const std::vector<size_t>& shape) {
    if (shape.empty()) return 1;
    return std::accumulate(shape.begin(), shape.end(), size_t{1}, std::multiplies<size_t>());
}

void assert_same_shape(const Tensor& a, const Tensor& b, const char* op_name) {
    if (a.shape() != b.shape()) {
        throw std::runtime_error(std::string(op_name) + ": shape mismatch");
    }
}

}  // namespace

Tensor::Tensor(std::vector<size_t> shape, float fill_value)
    : shape_(std::move(shape)), data_(numel(shape_), fill_value) {}

Tensor::Tensor(std::initializer_list<size_t> shape, float fill_value)
    : Tensor(std::vector<size_t>(shape), fill_value) {}

Tensor Tensor::zeros(const std::vector<size_t>& shape) {
    return Tensor(shape, 0.0f);
}

Tensor Tensor::ones(const std::vector<size_t>& shape) {
    return Tensor(shape, 1.0f);
}

Tensor Tensor::randn(const std::vector<size_t>& shape, float mean, float stddev, unsigned seed) {
    Tensor t(shape, 0.0f);
    std::mt19937 gen(seed);
    std::normal_distribution<float> dist(mean, stddev);
    for (float& v : t.data_) {
        v = dist(gen);
    }
    return t;
}

size_t Tensor::size() const {
    return data_.size();
}

size_t Tensor::ndim() const {
    return shape_.size();
}

const std::vector<size_t>& Tensor::shape() const {
    return shape_;
}

float* Tensor::raw_data() {
    return data_.data();
}

const float* Tensor::raw_data() const {
    return data_.data();
}

std::vector<float>& Tensor::data() {
    return data_;
}

const std::vector<float>& Tensor::data() const {
    return data_;
}

float& Tensor::at(size_t i) {
    return data_.at(i);
}

const float& Tensor::at(size_t i) const {
    return data_.at(i);
}

float& Tensor::at(size_t i, size_t j) {
    if (shape_.size() != 2) throw std::runtime_error("at(i,j): tensor is not 2D");
    return data_.at(i * shape_.at(1) + j);
}

const float& Tensor::at(size_t i, size_t j) const {
    if (shape_.size() != 2) throw std::runtime_error("at(i,j): tensor is not 2D");
    return data_.at(i * shape_.at(1) + j);
}

Tensor Tensor::reshape(const std::vector<size_t>& new_shape) const {
    if (numel(new_shape) != size()) {
        throw std::runtime_error("reshape: element count mismatch");
    }
    Tensor out(new_shape);
    out.data_ = data_;
    return out;
}

Tensor Tensor::transpose2d() const {
    if (shape_.size() != 2) throw std::runtime_error("transpose2d: tensor is not 2D");
    Tensor out({shape_.at(1), shape_.at(0)}, 0.0f);
    for (size_t i = 0; i < shape_.at(0); ++i) {
        for (size_t j = 0; j < shape_.at(1); ++j) {
            out.at(j, i) = at(i, j);
        }
    }
    return out;
}

std::string Tensor::shape_string() const {
    std::ostringstream oss;
    oss << "(";
    for (size_t i = 0; i < shape_.size(); ++i) {
        oss << shape_.at(i);
        if (i + 1 != shape_.size()) oss << ", ";
    }
    oss << ")";
    return oss.str();
}

Tensor add(const Tensor& a, const Tensor& b) {
    assert_same_shape(a, b, "add");
    Tensor out(a.shape(), 0.0f);
    for (size_t i = 0; i < a.size(); ++i) out.at(i) = a.at(i) + b.at(i);
    return out;
}

Tensor add(const Tensor& a, float c) {
    Tensor out(a.shape(), 0.0f);
    for (size_t i = 0; i < a.size(); ++i) out.at(i) = a.at(i) + c;
    return out;
}

Tensor sub(const Tensor& a, const Tensor& b) {
    assert_same_shape(a, b, "sub");
    Tensor out(a.shape(), 0.0f);
    for (size_t i = 0; i < a.size(); ++i) out.at(i) = a.at(i) - b.at(i);
    return out;
}

Tensor mul(const Tensor& a, const Tensor& b) {
    assert_same_shape(a, b, "mul");
    Tensor out(a.shape(), 0.0f);
    for (size_t i = 0; i < a.size(); ++i) out.at(i) = a.at(i) * b.at(i);
    return out;
}

Tensor mul(const Tensor& a, float c) {
    Tensor out(a.shape(), 0.0f);
    for (size_t i = 0; i < a.size(); ++i) out.at(i) = a.at(i) * c;
    return out;
}

Tensor div(const Tensor& a, float c) {
    Tensor out(a.shape(), 0.0f);
    for (size_t i = 0; i < a.size(); ++i) out.at(i) = a.at(i) / c;
    return out;
}

Tensor matmul(const Tensor& a, const Tensor& b) {
    if (a.ndim() != 2 || b.ndim() != 2) throw std::runtime_error("matmul: 2D tensors required");
    const size_t m = a.shape().at(0);
    const size_t k1 = a.shape().at(1);
    const size_t k2 = b.shape().at(0);
    const size_t n = b.shape().at(1);
    if (k1 != k2) throw std::runtime_error("matmul: inner dim mismatch");
    Tensor out({m, n}, 0.0f);
    for (size_t i = 0; i < m; ++i) {
        for (size_t j = 0; j < n; ++j) {
            float acc = 0.0f;
            for (size_t p = 0; p < k1; ++p) acc += a.at(i, p) * b.at(p, j);
            out.at(i, j) = acc;
        }
    }
    return out;
}

Tensor relu(const Tensor& x) {
    Tensor out(x.shape(), 0.0f);
    for (size_t i = 0; i < x.size(); ++i) out.at(i) = std::max(0.0f, x.at(i));
    return out;
}

Tensor sigmoid(const Tensor& x) {
    Tensor out(x.shape(), 0.0f);
    for (size_t i = 0; i < x.size(); ++i) out.at(i) = 1.0f / (1.0f + std::exp(-x.at(i)));
    return out;
}

Tensor softmax(const Tensor& x) {
    if (x.ndim() != 2) throw std::runtime_error("softmax: expected 2D logits");
    const size_t batch = x.shape().at(0);
    const size_t cls = x.shape().at(1);
    Tensor out({batch, cls}, 0.0f);
    for (size_t i = 0; i < batch; ++i) {
        float max_v = x.at(i, 0);
        for (size_t j = 1; j < cls; ++j) max_v = std::max(max_v, x.at(i, j));
        float sum_exp = 0.0f;
        for (size_t j = 0; j < cls; ++j) {
            out.at(i, j) = std::exp(x.at(i, j) - max_v);
            sum_exp += out.at(i, j);
        }
        for (size_t j = 0; j < cls; ++j) out.at(i, j) /= sum_exp;
    }
    return out;
}

Tensor sum(const Tensor& x, int axis) {
    if (axis == -1) {
        Tensor out({1}, 0.0f);
        for (float v : x.data()) out.at(0) += v;
        return out;
    }
    if (x.ndim() != 2) throw std::runtime_error("sum: axis sum supports only 2D tensors");
    const size_t rows = x.shape().at(0);
    const size_t cols = x.shape().at(1);
    if (axis == 0) {
        Tensor out({cols}, 0.0f);
        for (size_t j = 0; j < cols; ++j) {
            for (size_t i = 0; i < rows; ++i) out.at(j) += x.at(i, j);
        }
        return out;
    }
    if (axis == 1) {
        Tensor out({rows}, 0.0f);
        for (size_t i = 0; i < rows; ++i) {
            for (size_t j = 0; j < cols; ++j) out.at(i) += x.at(i, j);
        }
        return out;
    }
    throw std::runtime_error("sum: invalid axis");
}

Tensor mean(const Tensor& x, int axis) {
    Tensor s = sum(x, axis);
    if (axis == -1) return div(s, static_cast<float>(x.size()));
    if (x.ndim() != 2) throw std::runtime_error("mean: axis mean supports only 2D tensors");
    if (axis == 0) return div(s, static_cast<float>(x.shape().at(0)));
    if (axis == 1) return div(s, static_cast<float>(x.shape().at(1)));
    throw std::runtime_error("mean: invalid axis");
}

std::vector<int> argmax(const Tensor& x, int axis) {
    if (x.ndim() != 2 || axis != 1) throw std::runtime_error("argmax: only axis=1 for 2D tensor is supported");
    const size_t rows = x.shape().at(0);
    const size_t cols = x.shape().at(1);
    std::vector<int> out(rows, 0);
    for (size_t i = 0; i < rows; ++i) {
        size_t best = 0;
        for (size_t j = 1; j < cols; ++j) {
            if (x.at(i, j) > x.at(i, best)) best = j;
        }
        out.at(i) = static_cast<int>(best);
    }
    return out;
}

float softmax_cross_entropy(const Tensor& logits, const std::vector<int>& labels) {
    if (logits.ndim() != 2) throw std::runtime_error("softmax_cross_entropy: logits must be 2D");
    const size_t batch = logits.shape().at(0);
    const size_t cls = logits.shape().at(1);
    if (labels.size() != batch) throw std::runtime_error("softmax_cross_entropy: label batch mismatch");
    Tensor prob = softmax(logits);
    float loss = 0.0f;
    for (size_t i = 0; i < batch; ++i) {
        const int t = labels.at(i);
        if (t < 0 || static_cast<size_t>(t) >= cls) throw std::runtime_error("softmax_cross_entropy: invalid label id");
        loss += -std::log(prob.at(i, static_cast<size_t>(t)) + 1e-7f);
    }
    return loss / static_cast<float>(batch);
}

Tensor softmax_cross_entropy_grad(const Tensor& logits, const std::vector<int>& labels) {
    if (logits.ndim() != 2) throw std::runtime_error("softmax_cross_entropy_grad: logits must be 2D");
    const size_t batch = logits.shape().at(0);
    const size_t cls = logits.shape().at(1);
    if (labels.size() != batch) throw std::runtime_error("softmax_cross_entropy_grad: label batch mismatch");
    Tensor grad = softmax(logits);
    for (size_t i = 0; i < batch; ++i) {
        const int t = labels.at(i);
        if (t < 0 || static_cast<size_t>(t) >= cls) throw std::runtime_error("softmax_cross_entropy_grad: invalid label id");
        grad.at(i, static_cast<size_t>(t)) -= 1.0f;
    }
    return div(grad, static_cast<float>(batch));
}

}  // namespace dezero
