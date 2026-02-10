#ifndef DEZERO_CONV_HPP
#define DEZERO_CONV_HPP

#include <cstddef>
#include <vector>

#include "dezero/tensor.hpp"

namespace dezero {

Tensor conv2d_nchw(
    const Tensor& x,        // (N, C_in, H, W)
    const Tensor& w,        // (C_out, C_in, KH, KW)
    const Tensor& b,        // (C_out)
    size_t stride = 1,
    size_t pad = 0);

Tensor max_pool2d_nchw(
    const Tensor& x,        // (N, C, H, W)
    size_t kernel_size,
    size_t stride);

}  // namespace dezero

#endif  // DEZERO_CONV_HPP
