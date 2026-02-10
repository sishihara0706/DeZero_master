#include "dezero/nn.hpp"

#include <cmath>
#include <stdexcept>

namespace dezero {

Parameter::Parameter(const Tensor& data_) : data(data_), grad(Tensor::zeros(data_.shape())) {}

void Parameter::zero_grad() {
    grad = Tensor::zeros(data.shape());
}

Linear::Linear(size_t in_features, size_t out_features)
    : W_(Tensor::randn({in_features, out_features}, 0.0f, 0.02f)),
      b_(Tensor::zeros({out_features})) {}

Tensor Linear::forward(const Tensor& x) {
    if (x.ndim() != 2 || x.shape().at(1) != W_.data.shape().at(0)) {
        throw std::runtime_error("Linear::forward: input shape mismatch");
    }
    x_cache_ = x;
    Tensor y = matmul(x, W_.data);
    const size_t batch = y.shape().at(0);
    const size_t out_features = y.shape().at(1);
    for (size_t i = 0; i < batch; ++i) {
        for (size_t j = 0; j < out_features; ++j) {
            y.at(i, j) += b_.data.at(j);
        }
    }
    return y;
}

Tensor Linear::backward(const Tensor& grad_output) {
    if (grad_output.ndim() != 2) throw std::runtime_error("Linear::backward: grad_output must be 2D");
    const size_t batch = grad_output.shape().at(0);
    Tensor x_t = x_cache_.transpose2d();
    W_.grad = div(matmul(x_t, grad_output), static_cast<float>(batch));
    b_.grad = mean(grad_output, 0);
    Tensor w_t = W_.data.transpose2d();
    return matmul(grad_output, w_t);
}

Parameter& Linear::weight() { return W_; }
Parameter& Linear::bias() { return b_; }
const Parameter& Linear::weight() const { return W_; }
const Parameter& Linear::bias() const { return b_; }

TwoLayerMLP::TwoLayerMLP(size_t in_features, size_t hidden_features, size_t out_features)
    : l1_(in_features, hidden_features), l2_(hidden_features, out_features) {}

Tensor TwoLayerMLP::forward(const Tensor& x) {
    z1_cache_ = l1_.forward(x);
    a1_cache_ = relu(z1_cache_);
    return l2_.forward(a1_cache_);
}

void TwoLayerMLP::backward(const Tensor& grad_logits) {
    Tensor grad_a1 = l2_.backward(grad_logits);
    Tensor relu_grad(grad_a1.shape(), 0.0f);
    for (size_t i = 0; i < grad_a1.size(); ++i) {
        relu_grad.at(i) = (z1_cache_.at(i) > 0.0f) ? grad_a1.at(i) : 0.0f;
    }
    (void)l1_.backward(relu_grad);
}

void TwoLayerMLP::zero_grad() {
    l1_.weight().zero_grad();
    l1_.bias().zero_grad();
    l2_.weight().zero_grad();
    l2_.bias().zero_grad();
}

std::vector<Parameter*> TwoLayerMLP::parameters() {
    return {&l1_.weight(), &l1_.bias(), &l2_.weight(), &l2_.bias()};
}

SGD::SGD(float lr) : lr_(lr) {}

void SGD::step(const std::vector<Parameter*>& params) {
    for (auto* p : params) {
        for (size_t i = 0; i < p->data.size(); ++i) {
            p->data.at(i) -= lr_ * p->grad.at(i);
        }
    }
}

Adam::Adam(float lr, float beta1, float beta2, float eps)
    : lr_(lr), beta1_(beta1), beta2_(beta2), eps_(eps) {}

void Adam::step(const std::vector<Parameter*>& params) {
    ++t_;
    if (m_.size() != params.size()) {
        m_.clear();
        v_.clear();
        for (const auto* p : params) {
            m_.push_back(Tensor::zeros(p->data.shape()));
            v_.push_back(Tensor::zeros(p->data.shape()));
        }
    }
    for (size_t idx = 0; idx < params.size(); ++idx) {
        auto* p = params.at(idx);
        auto& m = m_.at(idx);
        auto& v = v_.at(idx);
        const float b1t = 1.0f - std::pow(beta1_, static_cast<float>(t_));
        const float b2t = 1.0f - std::pow(beta2_, static_cast<float>(t_));
        for (size_t i = 0; i < p->data.size(); ++i) {
            const float g = p->grad.at(i);
            m.at(i) = beta1_ * m.at(i) + (1.0f - beta1_) * g;
            v.at(i) = beta2_ * v.at(i) + (1.0f - beta2_) * g * g;
            const float m_hat = m.at(i) / b1t;
            const float v_hat = v.at(i) / b2t;
            p->data.at(i) -= lr_ * m_hat / (std::sqrt(v_hat) + eps_);
        }
    }
}

}  // namespace dezero
