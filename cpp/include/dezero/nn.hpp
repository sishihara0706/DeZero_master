#ifndef DEZERO_NN_HPP
#define DEZERO_NN_HPP

#include <vector>

#include "dezero/tensor.hpp"

namespace dezero {

struct Parameter {
    Tensor data;
    Tensor grad;

    explicit Parameter(const Tensor& data_);
    void zero_grad();
};

class Linear {
public:
    Linear(size_t in_features, size_t out_features);

    Tensor forward(const Tensor& x);
    Tensor backward(const Tensor& grad_output);

    Parameter& weight();
    Parameter& bias();
    const Parameter& weight() const;
    const Parameter& bias() const;

private:
    Parameter W_;
    Parameter b_;
    Tensor x_cache_;
};

class TwoLayerMLP {
public:
    TwoLayerMLP(size_t in_features, size_t hidden_features, size_t out_features);

    Tensor forward(const Tensor& x);
    void backward(const Tensor& grad_logits);
    void zero_grad();
    std::vector<Parameter*> parameters();

private:
    Linear l1_;
    Linear l2_;
    Tensor z1_cache_;
    Tensor a1_cache_;
};

class Optimizer {
public:
    virtual ~Optimizer() = default;
    virtual void step(const std::vector<Parameter*>& params) = 0;
};

class SGD final : public Optimizer {
public:
    explicit SGD(float lr);
    void step(const std::vector<Parameter*>& params) override;

private:
    float lr_;
};

class Adam final : public Optimizer {
public:
    Adam(float lr = 1e-3f, float beta1 = 0.9f, float beta2 = 0.999f, float eps = 1e-8f);
    void step(const std::vector<Parameter*>& params) override;

private:
    float lr_;
    float beta1_;
    float beta2_;
    float eps_;
    size_t t_{0};
    std::vector<Tensor> m_;
    std::vector<Tensor> v_;
};

}  // namespace dezero

#endif  // DEZERO_NN_HPP
