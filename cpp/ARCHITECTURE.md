# DeZero C++ アーキテクチャ

このドキュメントは `cpp/` 実装の構造を、依存関係中心に1ページで整理したものです。

## 1. 全体レイヤ

```text
examples/*, tests/*
        |
        v
  +-------------+
  | dezero_core |
  +-------------+
   |   |   |   |
   |   |   |   +-- backend (CPU/CUDA抽象)
   |   |   +------ conv (naive CPU forward)
   |   +---------- data (Dataset/DataLoader)
   +-------------- scalar autograd + tensor + nn
```

ビルド定義: `cpp/CMakeLists.txt`

## 2. 主要モジュール

### A. Scalar Autograd (Phase 1)

- `Variable`: 値・grad・creatorを保持
- `Function`: `forward/backward` 抽象
- `ops`: Add/Mul/Sub/Div/Exp/Square/Pow

関連ファイル:

- `cpp/include/dezero/variable.hpp`
- `cpp/include/dezero/function.hpp`
- `cpp/include/dezero/ops.hpp`
- `cpp/src/variable.cpp`
- `cpp/src/function.cpp`
- `cpp/src/ops.cpp`

依存:

```text
ops -> Function -> Variable
Variable::backward -> Function::backward
```

### B. Tensor Math (Phase 2)

- `Tensor`（shape + flat buffer）
- 数値演算（`matmul`, `relu`, `softmax`, `softmax_cross_entropy` など）

関連ファイル:

- `cpp/include/dezero/tensor.hpp`
- `cpp/src/tensor.cpp`

### C. NN/Optimizer (Phase 3)

- `Parameter`
- `Linear`
- `TwoLayerMLP`
- `SGD`, `Adam`

関連ファイル:

- `cpp/include/dezero/nn.hpp`
- `cpp/src/nn.cpp`

依存:

```text
nn -> tensor
```

### D. Data Pipeline (Phase 4)

- `Dataset` 抽象
- `SpiralDataset`
- `DataLoader`

関連ファイル:

- `cpp/include/dezero/data.hpp`
- `cpp/src/data.cpp`

依存:

```text
data -> tensor
examples/spiral_train -> data + nn + tensor
```

### E. Conv/Pool (Phase 5, partial)

- `conv2d_nchw` forward
- `max_pool2d_nchw` forward

関連ファイル:

- `cpp/include/dezero/conv.hpp`
- `cpp/src/conv.cpp`

依存:

```text
conv -> tensor
```

### F. Backend Abstraction (Phase 6, partial)

- `DeviceType {CPU, CUDA}`
- `Backend::cuda_available()`（現状 `false`）

関連ファイル:

- `cpp/include/dezero/backend.hpp`
- `cpp/src/backend.cpp`

## 3. 主要実行フロー

### 3.1 Autogradサンプル

`cpp/examples/autograd_smoke.cpp`

```text
make_variable
  -> ops chain (square -> exp -> square)
  -> backward()
  -> grad参照
```

### 3.2 学習サンプル

`cpp/examples/spiral_train.cpp`

```text
SpiralDataset + DataLoader
  -> model.forward(x)
  -> softmax_cross_entropy
  -> softmax_cross_entropy_grad
  -> model.backward(grad)
  -> optimizer.step(params)
```

## 4. テストマップ

- `cpp/tests/test_autograd.cpp`: scalar autograd
- `cpp/tests/test_tensor.cpp`: tensor演算
- `cpp/tests/test_nn.cpp`: MLP + optimizer
- `cpp/tests/test_data.cpp`: dataset/dataloader
- `cpp/tests/test_conv.cpp`: conv/pool forward
- `cpp/tests/test_backend.cpp`: backend抽象

## 5. 現状の設計上のポイント

- scalar autograd と tensor/nn は現時点で分離されている
- tensor側は手動backward中心（汎用autograd未接続）
- conv/pool は forward のみ
- backendは拡張ポイントのみ実装済み
