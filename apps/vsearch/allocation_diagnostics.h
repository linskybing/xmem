#pragma once
#include <stdexcept>
#include <string>

#include "core/cuda_raii.h"

namespace vsearch {

template <class Operation>
auto allocation_stage(const char* owner, size_t bytes, bool gpu, Operation operation)
{
    try {
        return operation();
    } catch (const std::exception& e) {
        std::string message = owner;
        if (bytes) message += " requested_bytes=" + std::to_string(bytes);
        size_t available, total;
        if (gpu && cuMemGetInfo(&available, &total) == CUDA_SUCCESS)
            message += " vram_available_bytes=" + std::to_string(available) + " vram_total_bytes=" + std::to_string(total);
        throw std::runtime_error(message + ": " + e.what());
    }
}

template <class T>
auto device_buffer(const char* owner, size_t count)
{
    if (count > SIZE_MAX / sizeof(T)) throw std::overflow_error(std::string(owner) + ": request size overflow");
    return allocation_stage(owner, count * sizeof(T), true, [=] { return xmem::arbiter::RtDeviceMem<T>(count); });
}

}  // namespace vsearch
