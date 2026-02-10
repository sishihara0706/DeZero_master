#include <cmath>
#include <cstdlib>
#include <iostream>

#include "dezero/ops.hpp"

namespace {

bool nearly_equal(float a, float b, float tol = 1e-4f) {
    return std::fabs(a - b) < tol;
}

float numerical_diff(float x, float eps = 1e-4f) {
    using namespace dezero;
    auto x0 = make_variable(x - eps);
    auto x1 = make_variable(x + eps);
    auto y0 = square(exp(square(x0)));
    auto y1 = square(exp(square(x1)));
    return (y1->data() - y0->data()) / (2.0f * eps);
}

int test_chain_rule() {
    using namespace dezero;
    auto x = make_variable(0.5f);
    auto y = square(exp(square(x)));
    y->backward();
    const float expected = numerical_diff(0.5f);
    if (!nearly_equal(x->grad(), expected, 1e-3f)) {
        std::cerr << "test_chain_rule failed: grad=" << x->grad()
                  << " expected=" << expected << "\n";
        return 1;
    }
    return 0;
}

int test_branch_grad_accumulation() {
    using namespace dezero;
    auto x = make_variable(3.0f);
    auto y = add(x, x);
    y->backward();
    if (!nearly_equal(x->grad(), 2.0f)) {
        std::cerr << "test_branch_grad_accumulation failed: grad=" << x->grad() << "\n";
        return 1;
    }
    return 0;
}

int test_mul_sub_div() {
    using namespace dezero;
    auto x = make_variable(4.0f);
    auto y = div(sub(mul(x, 3.0f), 2.0f), 5.0f);  // y=(3x-2)/5
    y->backward();
    if (!nearly_equal(x->grad(), 0.6f)) {
        std::cerr << "test_mul_sub_div failed: grad=" << x->grad() << "\n";
        return 1;
    }
    return 0;
}

int test_clear_intermediate_grad() {
    using namespace dezero;
    auto x = make_variable(2.0f);
    auto a = square(x);
    auto b = exp(a);
    auto y = square(b);
    y->backward(false);
    if (a->has_grad() || b->has_grad()) {
        std::cerr << "test_clear_intermediate_grad failed: intermediate grad retained\n";
        return 1;
    }
    return 0;
}

}  // namespace

int main() {
    if (test_chain_rule() != 0) return EXIT_FAILURE;
    if (test_branch_grad_accumulation() != 0) return EXIT_FAILURE;
    if (test_mul_sub_div() != 0) return EXIT_FAILURE;
    if (test_clear_intermediate_grad() != 0) return EXIT_FAILURE;

    std::cout << "All Phase-1 autograd tests passed.\n";
    return EXIT_SUCCESS;
}
