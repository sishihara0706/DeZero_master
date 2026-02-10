#include <cmath>
#include <cstdlib>
#include <iostream>

#include "dezero/tensor.hpp"

namespace {

bool near(float a, float b, float tol = 1e-5f) { return std::fabs(a - b) < tol; }

int test_matmul() {
    using namespace dezero;
    Tensor a({2, 3}, 0.0f);
    Tensor b({3, 2}, 0.0f);
    a.at(0, 0) = 1; a.at(0, 1) = 2; a.at(0, 2) = 3;
    a.at(1, 0) = 4; a.at(1, 1) = 5; a.at(1, 2) = 6;
    b.at(0, 0) = 7; b.at(0, 1) = 8;
    b.at(1, 0) = 9; b.at(1, 1) = 10;
    b.at(2, 0) = 11; b.at(2, 1) = 12;
    Tensor c = matmul(a, b);
    if (!near(c.at(0, 0), 58) || !near(c.at(1, 1), 154)) return 1;
    return 0;
}

int test_softmax_ce() {
    using namespace dezero;
    Tensor logits({2, 3}, 0.0f);
    logits.at(0, 0) = 2.0f; logits.at(0, 1) = 0.0f; logits.at(0, 2) = -1.0f;
    logits.at(1, 0) = 0.0f; logits.at(1, 1) = 2.0f; logits.at(1, 2) = -1.0f;
    const std::vector<int> t{0, 1};
    float loss = softmax_cross_entropy(logits, t);
    if (!(loss > 0.0f && loss < 1.0f)) return 1;
    Tensor g = softmax_cross_entropy_grad(logits, t);
    if (g.shape().at(0) != 2 || g.shape().at(1) != 3) return 1;
    return 0;
}

}  // namespace

int main() {
    if (test_matmul() != 0) {
        std::cerr << "test_matmul failed\n";
        return EXIT_FAILURE;
    }
    if (test_softmax_ce() != 0) {
        std::cerr << "test_softmax_ce failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "tensor tests passed\n";
    return EXIT_SUCCESS;
}
