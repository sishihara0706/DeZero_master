#include "dezero/ops.hpp"

#include <cmath>
#include <memory>
#include <stdexcept>
#include <vector>

#include "dezero/function.hpp"

namespace dezero {
namespace {

class Add final : public Function {
protected:
    float forward(const std::vector<float>& xs) override {
        return xs.at(0) + xs.at(1);
    }
    std::vector<float> backward(float gy) override {
        return {gy, gy};
    }
};

class Mul final : public Function {
protected:
    float forward(const std::vector<float>& xs) override {
        return xs.at(0) * xs.at(1);
    }
    std::vector<float> backward(float gy) override {
        const auto& ins = inputs();
        return {gy * ins.at(1)->data(), gy * ins.at(0)->data()};
    }
};

class Neg final : public Function {
protected:
    float forward(const std::vector<float>& xs) override {
        return -xs.at(0);
    }
    std::vector<float> backward(float gy) override {
        return {-gy};
    }
};

class Sub final : public Function {
protected:
    float forward(const std::vector<float>& xs) override {
        return xs.at(0) - xs.at(1);
    }
    std::vector<float> backward(float gy) override {
        return {gy, -gy};
    }
};

class Div final : public Function {
protected:
    float forward(const std::vector<float>& xs) override {
        return xs.at(0) / xs.at(1);
    }
    std::vector<float> backward(float gy) override {
        const auto& ins = inputs();
        const float x0 = ins.at(0)->data();
        const float x1 = ins.at(1)->data();
        return {gy / x1, gy * (-x0 / (x1 * x1))};
    }
};

class Square final : public Function {
protected:
    float forward(const std::vector<float>& xs) override {
        return xs.at(0) * xs.at(0);
    }
    std::vector<float> backward(float gy) override {
        const float x = inputs().at(0)->data();
        return {gy * 2.0f * x};
    }
};

class Exp final : public Function {
protected:
    float forward(const std::vector<float>& xs) override {
        return std::exp(xs.at(0));
    }
    std::vector<float> backward(float gy) override {
        const float x = inputs().at(0)->data();
        return {gy * std::exp(x)};
    }
};

class Pow final : public Function {
public:
    explicit Pow(float c) : c_(c) {}

protected:
    float forward(const std::vector<float>& xs) override {
        return std::pow(xs.at(0), c_);
    }
    std::vector<float> backward(float gy) override {
        const float x = inputs().at(0)->data();
        return {gy * c_ * std::pow(x, c_ - 1.0f)};
    }

private:
    float c_;
};

VariablePtr scalar(float c) {
    return make_variable(c);
}

}  // namespace

VariablePtr add(const VariablePtr& x0, const VariablePtr& x1) {
    return (*std::make_shared<Add>())({x0, x1});
}

VariablePtr mul(const VariablePtr& x0, const VariablePtr& x1) {
    return (*std::make_shared<Mul>())({x0, x1});
}

VariablePtr neg(const VariablePtr& x) {
    return (*std::make_shared<Neg>())({x});
}

VariablePtr sub(const VariablePtr& x0, const VariablePtr& x1) {
    return (*std::make_shared<Sub>())({x0, x1});
}

VariablePtr div(const VariablePtr& x0, const VariablePtr& x1) {
    return (*std::make_shared<Div>())({x0, x1});
}

VariablePtr square(const VariablePtr& x) {
    return (*std::make_shared<Square>())({x});
}

VariablePtr exp(const VariablePtr& x) {
    return (*std::make_shared<Exp>())({x});
}

VariablePtr pow(const VariablePtr& x, float c) {
    return (*std::make_shared<Pow>(c))({x});
}

VariablePtr add(const VariablePtr& x, float c) {
    return add(x, scalar(c));
}

VariablePtr mul(const VariablePtr& x, float c) {
    return mul(x, scalar(c));
}

VariablePtr sub(const VariablePtr& x, float c) {
    return sub(x, scalar(c));
}

VariablePtr rsub(float c, const VariablePtr& x) {
    return sub(scalar(c), x);
}

VariablePtr div(const VariablePtr& x, float c) {
    if (c == 0.0f) {
        throw std::runtime_error("Division by zero.");
    }
    return div(x, scalar(c));
}

VariablePtr rdiv(float c, const VariablePtr& x) {
    return div(scalar(c), x);
}

}  // namespace dezero
