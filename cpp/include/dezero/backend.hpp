#ifndef DEZERO_BACKEND_HPP
#define DEZERO_BACKEND_HPP

#include <string>

namespace dezero {

enum class DeviceType {
    CPU,
    CUDA
};

class Backend {
public:
    static bool cuda_available();
    static DeviceType default_device();
    static std::string device_name(DeviceType device);
};

}  // namespace dezero

#endif  // DEZERO_BACKEND_HPP
