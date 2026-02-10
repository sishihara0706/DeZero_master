# DeZero C++ (Phase 1) 使い方

このドキュメントは `cpp/` に実装した C++移植版の利用手順です。  
現時点では **CPU実装中心** で、以下のフェーズ成果を含みます。

- Phase 1: スカラAutogradコア
- Phase 2: Tensor演算（CPU）
- Phase 3: `Linear` / `TwoLayerMLP` / `SGD` / `Adam`
- Phase 4: `SpiralDataset` / `DataLoader`
- Phase 5: Naive `conv2d` / `max_pool2d`（forward）
- Phase 6: Backend抽象化（CUDAスタブ）
- Phase 7: 例・ベンチマーク・テスト整備

## 1. ビルド

プロジェクトルート (`DeZero_master`) で実行します。

```bash
cmake -S cpp -B cpp/build
cmake --build cpp/build -j
```

## 2. テスト実行

```bash
ctest --test-dir cpp/build --output-on-failure
```

全テストが `Passed` になれば成功です。

## 3. サンプル実行

```bash
./cpp/build/autograd_smoke
./cpp/build/spiral_train
./cpp/build/benchmark_matmul
```

実行例:

```text
x=0.5
y=1.64872
dy/dx=3.29744
```

## 4. C++コードから使う最小例

```cpp
#include "dezero/ops.hpp"

int main() {
    using namespace dezero;
    auto x = make_variable(0.5f);
    auto y = square(exp(square(x)));
    y->backward();
    // x->grad() に dy/dx が入る
}
```

## 5. 利用可能な主な機能

- `add`
- `mul`
- `neg`
- `sub`
- `div`
- `square`
- `exp`
- `pow`

`Variable` は以下を提供します。

- `data()`
- `grad()`
- `has_grad()`
- `cleargrad()`
- `backward(bool retain_grad = false)`

`Tensor` は以下を提供します。

- `matmul`
- `relu` / `sigmoid` / `softmax`
- `softmax_cross_entropy`
- `sum` / `mean` / `argmax`

NN関連:

- `Linear`
- `TwoLayerMLP`
- `SGD`
- `Adam`

データ関連:

- `SpiralDataset`
- `DataLoader`

Conv関連:

- `conv2d_nchw` (naive CPU)
- `max_pool2d_nchw` (naive CPU)

## 6. 現在の制限

- 高速化（BLAS/SIMD/CUDA）は未対応
- Conv/Poolの backward は未対応
- 本実装は最小学習用途で、PyTorch互換APIは未実装

## 7. 関連ファイル

- `cpp/CMakeLists.txt`
- `cpp/include/dezero/variable.hpp`
- `cpp/include/dezero/function.hpp`
- `cpp/include/dezero/ops.hpp`
- `cpp/include/dezero/tensor.hpp`
- `cpp/include/dezero/nn.hpp`
- `cpp/include/dezero/data.hpp`
- `cpp/include/dezero/conv.hpp`
- `cpp/include/dezero/backend.hpp`
- `cpp/src/variable.cpp`
- `cpp/src/function.cpp`
- `cpp/src/ops.cpp`
- `cpp/src/tensor.cpp`
- `cpp/src/nn.cpp`
- `cpp/src/data.cpp`
- `cpp/src/conv.cpp`
- `cpp/src/backend.cpp`
- `cpp/tests/test_autograd.cpp`
- `cpp/tests/test_tensor.cpp`
- `cpp/tests/test_nn.cpp`
- `cpp/tests/test_data.cpp`
- `cpp/tests/test_conv.cpp`
- `cpp/tests/test_backend.cpp`
- `cpp/examples/autograd_smoke.cpp`
- `cpp/examples/spiral_train.cpp`
- `cpp/examples/benchmark_matmul.cpp`
