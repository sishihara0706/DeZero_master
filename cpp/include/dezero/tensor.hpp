#ifndef DEZERO_TENSOR_HPP
#define DEZERO_TENSOR_HPP

#include <cstddef>
#include <initializer_list>
#include <string>
#include <vector>

namespace dezero {

class Tensor {
public:
    Tensor() = default;
    Tensor(std::vector<size_t> shape, float fill_value = 0.0f);
    Tensor(std::initializer_list<size_t> shape, float fill_value = 0.0f);

    static Tensor zeros(const std::vector<size_t>& shape);
    static Tensor ones(const std::vector<size_t>& shape);
    static Tensor randn(const std::vector<size_t>& shape, float mean = 0.0f, float stddev = 1.0f, unsigned seed = 42);

    size_t size() const;
    size_t ndim() const;
    const std::vector<size_t>& shape() const;

    float* raw_data();
    const float* raw_data() const;
    std::vector<float>& data();
    const std::vector<float>& data() const;

    float& at(size_t i);
    const float& at(size_t i) const;
    float& at(size_t i, size_t j);
    const float& at(size_t i, size_t j) const;

    Tensor reshape(const std::vector<size_t>& new_shape) const;
    Tensor transpose2d() const;
    std::string shape_string() const;

private:
    std::vector<size_t> shape_;
    std::vector<float> data_;
};

Tensor add(const Tensor& a, const Tensor& b);
Tensor add(const Tensor& a, float c);
Tensor sub(const Tensor& a, const Tensor& b);
Tensor mul(const Tensor& a, const Tensor& b);
Tensor mul(const Tensor& a, float c);
Tensor div(const Tensor& a, float c);
Tensor matmul(const Tensor& a, const Tensor& b);
Tensor relu(const Tensor& x);
Tensor sigmoid(const Tensor& x);
Tensor softmax(const Tensor& x);
Tensor sum(const Tensor& x, int axis = -1);
Tensor mean(const Tensor& x, int axis = -1);
std::vector<int> argmax(const Tensor& x, int axis = 1);
float softmax_cross_entropy(const Tensor& logits, const std::vector<int>& labels);
Tensor softmax_cross_entropy_grad(const Tensor& logits, const std::vector<int>& labels);

}  // namespace dezero

#endif  // DEZERO_TENSOR_HPP
