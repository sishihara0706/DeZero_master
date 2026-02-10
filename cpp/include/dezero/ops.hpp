#ifndef DEZERO_OPS_HPP
#define DEZERO_OPS_HPP

#include "dezero/variable.hpp"

namespace dezero {

VariablePtr add(const VariablePtr& x0, const VariablePtr& x1);
VariablePtr mul(const VariablePtr& x0, const VariablePtr& x1);
VariablePtr neg(const VariablePtr& x);
VariablePtr sub(const VariablePtr& x0, const VariablePtr& x1);
VariablePtr div(const VariablePtr& x0, const VariablePtr& x1);
VariablePtr square(const VariablePtr& x);
VariablePtr exp(const VariablePtr& x);
VariablePtr pow(const VariablePtr& x, float c);

VariablePtr add(const VariablePtr& x, float c);
VariablePtr mul(const VariablePtr& x, float c);
VariablePtr sub(const VariablePtr& x, float c);
VariablePtr rsub(float c, const VariablePtr& x);
VariablePtr div(const VariablePtr& x, float c);
VariablePtr rdiv(float c, const VariablePtr& x);

}  // namespace dezero

#endif  // DEZERO_OPS_HPP
