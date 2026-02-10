#ifndef DEZERO_VARIABLE_HPP
#define DEZERO_VARIABLE_HPP

#include <memory>
#include <optional>

namespace dezero {

class Function;
using FunctionPtr = std::shared_ptr<Function>;

class Variable;
using VariablePtr = std::shared_ptr<Variable>;

class Variable : public std::enable_shared_from_this<Variable> {
public:
    explicit Variable(float data);

    float data() const;
    bool has_grad() const;
    float grad() const;
    int generation() const;

    void set_data(float value);
    void set_grad(float value);
    void cleargrad();
    void set_creator(const FunctionPtr& creator);
    FunctionPtr creator() const;

    void backward(bool retain_grad = false);

private:
    float data_;
    std::optional<float> grad_;
    FunctionPtr creator_;
    int generation_{0};
};

VariablePtr make_variable(float data);

}  // namespace dezero

#endif  // DEZERO_VARIABLE_HPP
