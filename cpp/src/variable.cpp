#include "dezero/variable.hpp"

#include <algorithm>
#include <stdexcept>
#include <unordered_set>
#include <vector>

#include "dezero/function.hpp"

namespace dezero {

Variable::Variable(float data) : data_(data) {}

float Variable::data() const {
    return data_;
}

bool Variable::has_grad() const {
    return grad_.has_value();
}

float Variable::grad() const {
    if (!grad_.has_value()) {
        throw std::runtime_error("Gradient is not set.");
    }
    return grad_.value();
}

int Variable::generation() const {
    return generation_;
}

void Variable::set_data(float value) {
    data_ = value;
}

void Variable::set_grad(float value) {
    grad_ = value;
}

void Variable::cleargrad() {
    grad_.reset();
}

void Variable::set_creator(const FunctionPtr& creator) {
    creator_ = creator;
    generation_ = creator ? creator->generation() + 1 : 0;
}

FunctionPtr Variable::creator() const {
    return creator_;
}

void Variable::backward(bool retain_grad) {
    if (!grad_.has_value()) {
        grad_ = 1.0f;
    }

    std::vector<FunctionPtr> funcs;
    std::unordered_set<const Function*> seen;

    auto add_func = [&](const FunctionPtr& f) {
        if (!f) {
            return;
        }
        if (seen.find(f.get()) != seen.end()) {
            return;
        }
        funcs.push_back(f);
        seen.insert(f.get());
        std::sort(funcs.begin(), funcs.end(),
                  [](const FunctionPtr& lhs, const FunctionPtr& rhs) {
                      return lhs->generation() < rhs->generation();
                  });
    };

    add_func(creator_);

    while (!funcs.empty()) {
        auto f = funcs.back();
        funcs.pop_back();

        auto output = f->outputs().at(0).lock();
        if (!output || !output->has_grad()) {
            continue;
        }
        const float gy = output->grad();
        const auto gxs = f->backward(gy);

        const auto& inputs = f->inputs();
        for (size_t i = 0; i < inputs.size(); ++i) {
            auto& x = inputs.at(i);
            const float gx = gxs.at(i);
            if (x->has_grad()) {
                x->set_grad(x->grad() + gx);
            } else {
                x->set_grad(gx);
            }
            add_func(x->creator());
        }

        if (!retain_grad) {
            output->cleargrad();
        }
    }
}

VariablePtr make_variable(float data) {
    return std::make_shared<Variable>(data);
}

}  // namespace dezero
