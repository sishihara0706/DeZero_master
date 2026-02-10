#include "dezero/conv.hpp"

#include <algorithm>
#include <stdexcept>

namespace dezero {
namespace {

size_t idx4(size_t n, size_t c, size_t h, size_t w, size_t C, size_t H, size_t W) {
    return ((n * C + c) * H + h) * W + w;
}

}  // namespace

Tensor conv2d_nchw(const Tensor& x, const Tensor& w, const Tensor& b, size_t stride, size_t pad) {
    if (x.ndim() != 4 || w.ndim() != 4 || b.ndim() != 1) throw std::runtime_error("conv2d_nchw: invalid ndim");
    const size_t N = x.shape().at(0);
    const size_t C_in = x.shape().at(1);
    const size_t H = x.shape().at(2);
    const size_t W = x.shape().at(3);
    const size_t C_out = w.shape().at(0);
    const size_t W_C_in = w.shape().at(1);
    const size_t KH = w.shape().at(2);
    const size_t KW = w.shape().at(3);
    if (C_in != W_C_in || b.shape().at(0) != C_out) throw std::runtime_error("conv2d_nchw: channel mismatch");
    const size_t out_h = (H + 2 * pad - KH) / stride + 1;
    const size_t out_w = (W + 2 * pad - KW) / stride + 1;
    Tensor y({N, C_out, out_h, out_w}, 0.0f);

    for (size_t n = 0; n < N; ++n) {
        for (size_t co = 0; co < C_out; ++co) {
            for (size_t oh = 0; oh < out_h; ++oh) {
                for (size_t ow = 0; ow < out_w; ++ow) {
                    float acc = b.at(co);
                    for (size_t ci = 0; ci < C_in; ++ci) {
                        for (size_t kh = 0; kh < KH; ++kh) {
                            for (size_t kw = 0; kw < KW; ++kw) {
                                const int ih = static_cast<int>(oh * stride + kh) - static_cast<int>(pad);
                                const int iw = static_cast<int>(ow * stride + kw) - static_cast<int>(pad);
                                if (ih < 0 || iw < 0 || ih >= static_cast<int>(H) || iw >= static_cast<int>(W)) continue;
                                const size_t x_i = idx4(n, ci, static_cast<size_t>(ih), static_cast<size_t>(iw), C_in, H, W);
                                const size_t w_i = idx4(co, ci, kh, kw, C_in, KH, KW);
                                acc += x.data().at(x_i) * w.data().at(w_i);
                            }
                        }
                    }
                    const size_t y_i = idx4(n, co, oh, ow, C_out, out_h, out_w);
                    y.data().at(y_i) = acc;
                }
            }
        }
    }
    return y;
}

Tensor max_pool2d_nchw(const Tensor& x, size_t kernel_size, size_t stride) {
    if (x.ndim() != 4) throw std::runtime_error("max_pool2d_nchw: x must be 4D");
    const size_t N = x.shape().at(0);
    const size_t C = x.shape().at(1);
    const size_t H = x.shape().at(2);
    const size_t W = x.shape().at(3);
    const size_t out_h = (H - kernel_size) / stride + 1;
    const size_t out_w = (W - kernel_size) / stride + 1;
    Tensor y({N, C, out_h, out_w}, 0.0f);

    for (size_t n = 0; n < N; ++n) {
        for (size_t c = 0; c < C; ++c) {
            for (size_t oh = 0; oh < out_h; ++oh) {
                for (size_t ow = 0; ow < out_w; ++ow) {
                    float mx = -1e30f;
                    for (size_t kh = 0; kh < kernel_size; ++kh) {
                        for (size_t kw = 0; kw < kernel_size; ++kw) {
                            const size_t ih = oh * stride + kh;
                            const size_t iw = ow * stride + kw;
                            const size_t x_i = idx4(n, c, ih, iw, C, H, W);
                            mx = std::max(mx, x.data().at(x_i));
                        }
                    }
                    const size_t y_i = idx4(n, c, oh, ow, C, out_h, out_w);
                    y.data().at(y_i) = mx;
                }
            }
        }
    }
    return y;
}

}  // namespace dezero
