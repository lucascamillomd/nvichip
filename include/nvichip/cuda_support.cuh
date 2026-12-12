#pragma once

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace nvichip {

inline void cuda_check(cudaError_t err, const char* operation) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA error in ") + operation + ": " + cudaGetErrorString(err));
    }
}

// Own scratch memory through early returns, failed device calls and I/O errors.
template<class T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(size_t count = 0) { allocate(count); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    ~DeviceBuffer() { if (data_) cudaFree(data_); }

    void swap(DeviceBuffer& other) noexcept { std::swap(data_, other.data_); }
    T* get() const { return data_; }
    operator T*() const { return get(); }

    void allocate(size_t count) {
        if (data_) cudaFree(data_);
        data_ = nullptr;
        if (count) cuda_check(cudaMalloc(&data_, count * sizeof(T)), "allocate device buffer");
    }

    void upload(const T* src, size_t count) {
        cuda_check(cudaMemcpy(data_, src, count * sizeof(T), cudaMemcpyHostToDevice), "upload device buffer");
    }

private:
    T* data_ = nullptr;
};

} // namespace nvichip
