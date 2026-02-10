#include <cstdlib>
#include <iostream>

#include "dezero/backend.hpp"

int main() {
    using namespace dezero;
    if (Backend::default_device() != DeviceType::CPU) {
        std::cerr << "default device should be CPU in current build\n";
        return EXIT_FAILURE;
    }
    if (Backend::device_name(DeviceType::CPU) != "cpu") {
        std::cerr << "device_name(cpu) mismatch\n";
        return EXIT_FAILURE;
    }
    std::cout << "backend tests passed\n";
    return EXIT_SUCCESS;
}
