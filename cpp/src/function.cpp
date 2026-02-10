#include "dezero/function.hpp"

#include <algorithm>

namespace dezero {

VariablePtr Function::operator()(const std::vector<VariablePtr>& inputs) {
    inputs_ = inputs;

    generation_ = 0;
    std::vector<float> xs;
    xs.reserve(inputs.size());
    for (const auto& input : inputs) {
        xs.push_back(input->data());
        generation_ = std::max(generation_, input->generation());
    }

    const float y = forward(xs);
    auto output = make_variable(y);
    output->set_creator(shared_from_this());
    outputs_.clear();
    outputs_.push_back(output);
    return output;
}

int Function::generation() const {
    return generation_;
}

const std::vector<VariablePtr>& Function::inputs() const {
    return inputs_;
}

const std::vector<std::weak_ptr<Variable>>& Function::outputs() const {
    return outputs_;
}

}  // namespace dezero
