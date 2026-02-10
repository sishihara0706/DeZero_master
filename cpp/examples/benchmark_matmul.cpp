#include <chrono>
#include <iostream>

#include "dezero/tensor.hpp"

int main() {
    using namespace dezero;
    Tensor a = Tensor::randn({128, 128}, 0.0f, 1.0f, 1);
    Tensor b = Tensor::randn({128, 128}, 0.0f, 1.0f, 2);
    const int iters = 20;
    auto start = std::chrono::high_resolution_clock::now();
    Tensor c;
    for (int i = 0; i < iters; ++i) {
        c = matmul(a, b);
    }
    auto end = std::chrono::high_resolution_clock::now();
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
    std::cout << "matmul 128x128 x20: " << ms << " ms\n";
    std::cout << "checksum: " << c.at(0, 0) << "\n";
    return 0;
}
