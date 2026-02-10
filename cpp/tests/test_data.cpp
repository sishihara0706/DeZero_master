#include <cstdlib>
#include <iostream>

#include "dezero/data.hpp"

int main() {
    using namespace dezero;
    SpiralDataset ds(10);
    if (ds.size() != 30) {
        std::cerr << "unexpected dataset size\n";
        return EXIT_FAILURE;
    }
    DataLoader loader(ds, 8, true);
    size_t seen = 0;
    while (loader.has_next()) {
        Batch b = loader.next();
        seen += b.t.size();
        if (b.x.ndim() != 2 || b.x.shape().at(1) != 2) {
            std::cerr << "invalid batch shape\n";
            return EXIT_FAILURE;
        }
    }
    if (seen != ds.size()) {
        std::cerr << "loader did not cover all samples\n";
        return EXIT_FAILURE;
    }
    std::cout << "data tests passed\n";
    return EXIT_SUCCESS;
}
