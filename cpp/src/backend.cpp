#include "dezero/backend.hpp"

namespace dezero {

bool Backend::cuda_available() {
    return false;
}

DeviceType Backend::default_device() {
    return DeviceType::CPU;
}

std::string Backend::device_name(DeviceType device) {
    return (device == DeviceType::CUDA) ? "cuda" : "cpu";
}

}  // namespace dezero
