#include <iostream>

#include "dezero/ops.hpp"

int main() {
    using namespace dezero;
    auto x = make_variable(0.5f);
    auto y = square(exp(square(x)));
    y->backward();

    std::cout << "x=" << x->data() << "\n";
    std::cout << "y=" << y->data() << "\n";
    std::cout << "dy/dx=" << x->grad() << "\n";
    return 0;
}
