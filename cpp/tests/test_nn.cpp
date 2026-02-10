#include <cstdlib>
#include <iostream>

#include "dezero/nn.hpp"

int main() {
    using namespace dezero;
    TwoLayerMLP model(2, 8, 3);
    Tensor x({4, 2}, 0.0f);
    x.at(0, 0) = 0.1f; x.at(0, 1) = 0.2f;
    x.at(1, 0) = 0.2f; x.at(1, 1) = 0.1f;
    x.at(2, 0) = -0.1f; x.at(2, 1) = 0.4f;
    x.at(3, 0) = 0.0f; x.at(3, 1) = -0.3f;
    std::vector<int> t{0, 1, 2, 1};
    Tensor logits = model.forward(x);
    float loss_before = softmax_cross_entropy(logits, t);
    Tensor grad = softmax_cross_entropy_grad(logits, t);
    model.zero_grad();
    model.backward(grad);
    SGD opt(0.1f);
    opt.step(model.parameters());
    float loss_after = softmax_cross_entropy(model.forward(x), t);
    if (!(loss_after <= loss_before + 1e-4f)) {
        std::cerr << "loss did not decrease: " << loss_before << " -> " << loss_after << "\n";
        return EXIT_FAILURE;
    }
    std::cout << "nn tests passed\n";
    return EXIT_SUCCESS;
}
