#include <iostream>

#include "dezero/data.hpp"
#include "dezero/nn.hpp"

int main() {
    using namespace dezero;
    SpiralDataset train_set(80);
    DataLoader loader(train_set, 30, true, 123);
    TwoLayerMLP model(2, 16, 3);
    Adam opt(0.05f);

    const size_t max_epoch = 30;
    for (size_t epoch = 0; epoch < max_epoch; ++epoch) {
        loader.reset();
        float epoch_loss = 0.0f;
        size_t batches = 0;
        while (loader.has_next()) {
            Batch batch = loader.next();
            Tensor logits = model.forward(batch.x);
            float loss = softmax_cross_entropy(logits, batch.t);
            Tensor grad = softmax_cross_entropy_grad(logits, batch.t);
            model.zero_grad();
            model.backward(grad);
            opt.step(model.parameters());
            epoch_loss += loss;
            ++batches;
        }
        if ((epoch + 1) % 10 == 0 || epoch == 0) {
            std::cout << "epoch " << (epoch + 1) << " loss " << (epoch_loss / static_cast<float>(batches)) << "\n";
        }
    }
    return 0;
}
