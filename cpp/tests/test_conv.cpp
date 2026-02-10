#include <cstdlib>
#include <iostream>

#include "dezero/conv.hpp"

int main() {
    using namespace dezero;
    Tensor x({1, 1, 4, 4}, 1.0f);
    Tensor w({1, 1, 3, 3}, 1.0f);
    Tensor b({1}, 0.0f);
    Tensor y = conv2d_nchw(x, w, b, 1, 0);
    if (y.shape() != std::vector<size_t>({1, 1, 2, 2})) {
        std::cerr << "unexpected conv output shape\n";
        return EXIT_FAILURE;
    }
    if (y.data().at(0) != 9.0f) {
        std::cerr << "unexpected conv value\n";
        return EXIT_FAILURE;
    }
    Tensor p = max_pool2d_nchw(x, 2, 2);
    if (p.shape() != std::vector<size_t>({1, 1, 2, 2})) {
        std::cerr << "unexpected pool output shape\n";
        return EXIT_FAILURE;
    }
    std::cout << "conv tests passed\n";
    return EXIT_SUCCESS;
}
