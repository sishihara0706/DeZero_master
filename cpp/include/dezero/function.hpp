#ifndef DEZERO_FUNCTION_HPP
#define DEZERO_FUNCTION_HPP

#include <memory>
#include <vector>

#include "dezero/variable.hpp"

namespace dezero {

class Function : public std::enable_shared_from_this<Function> {
public:
    virtual ~Function() = default;

    VariablePtr operator()(const std::vector<VariablePtr>& inputs);

    int generation() const;
    const std::vector<VariablePtr>& inputs() const;
    const std::vector<std::weak_ptr<Variable>>& outputs() const;

protected:
    virtual float forward(const std::vector<float>& xs) = 0;
    virtual std::vector<float> backward(float gy) = 0;

private:
    std::vector<VariablePtr> inputs_;
    std::vector<std::weak_ptr<Variable>> outputs_;
    int generation_{0};

    friend class Variable;
};

}  // namespace dezero

#endif  // DEZERO_FUNCTION_HPP
