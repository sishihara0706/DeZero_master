# DeZero C++ 開発ステータス

最終更新: 2026-02-09

## 1. フェーズ別ステータス

| フェーズ | 状態 | 実装状況 |
|:--|:--|:--|
| Phase 1: Autogradコア | 完了 | スカラ `Variable/Function/backward` 実装・テスト済み |
| Phase 2: Tensor演算 (CPU) | 完了 | `Tensor` と基本演算、`matmul`、`softmax`、lossを実装 |
| Phase 3: NN/Optimizer | 完了 | `Linear`、`TwoLayerMLP`、`SGD`、`Adam` 実装 |
| Phase 4: Dataset/DataLoader | 完了 | `SpiralDataset`、`DataLoader` 実装 |
| Phase 5: CNN演算 | 部分完了 | `conv2d_nchw`/`max_pool2d_nchw` の **forwardのみ** 実装 |
| Phase 6: GPU/Backend | 部分完了 | backend抽象化あり、CUDAはスタブ |
| Phase 7: 仕上げ | 部分完了 | サンプル・ベンチ・テスト・ドキュメント整備 |

## 2. 完了しているもの

- ビルド/テスト基盤 (`CMake` + `ctest`)
- スカラ自動微分
- CPU Tensor演算
- 2層MLPの学習ループ
- ミニバッチ用DataLoader
- NaiveなConv/Pool forward
- backend抽象化のAPI
- サンプル実行ファイル
- 単体テスト群

主要ファイル:

- `cpp/CMakeLists.txt`
- `cpp/src/variable.cpp`
- `cpp/src/function.cpp`
- `cpp/src/ops.cpp`
- `cpp/src/tensor.cpp`
- `cpp/src/nn.cpp`
- `cpp/src/data.cpp`
- `cpp/src/conv.cpp`
- `cpp/src/backend.cpp`

## 3. 未完了のもの

### 高優先度

- Conv/Pool backward 実装
- Convを使った学習サンプルと勾配テスト
- Tensor演算のブロードキャスト/reshape周辺の互換性強化

### 中優先度

- backend抽象を使った CPU/CUDA 切替実装
- CUDA kernelまたはcuBLAS/cuDNN連携
- GPU向けテスト追加

### 低優先度

- BLAS/SIMD最適化
- モデル拡張（VGG/ResNet相当）
- Pythonバインディング（pybind11）

## 4. 実行可能な確認コマンド

```bash
cmake -S cpp -B cpp/build
cmake --build cpp/build -j
ctest --test-dir cpp/build --output-on-failure
./cpp/build/autograd_smoke
./cpp/build/spiral_train
./cpp/build/benchmark_matmul
```

## 5. 完了判定の基準（次段）

- Phase 5 完了条件:
  `conv2d`/`pooling` の backward と数値勾配テストが通る
- Phase 6 完了条件:
  `Backend::cuda_available()==true` の構成でGPU実行・テストが通る
- Phase 7 完了条件:
  ベンチ比較、ドキュメント、サンプルが一式揃い、再現手順が固定化されている
