#pragma once

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace nvichip {

// Read-only mapping of a regular file. Large indexes need no zero-filled host
// staging buffers. The kernel can prefetch subsequent parts while CUDA starts.
class MappedFile {
public:
    explicit MappedFile(const std::string& path) {
        int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) throw std::runtime_error("Cannot open " + path);
        struct stat st{};
        if (fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size <= 0) {
            close(fd);
            throw std::runtime_error("Expected nonempty file: " + path);
        }
        size_ = static_cast<size_t>(st.st_size);
        void* addr = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (addr == MAP_FAILED) throw std::runtime_error("Cannot map " + path);
        bytes_ = static_cast<const uint8_t*>(addr);
        madvise(addr, size_, MADV_WILLNEED);
    }

    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;
    ~MappedFile() { munmap(const_cast<uint8_t*>(bytes_), size_); }

    size_t size() const { return size_; }
    const uint8_t* data() const { return bytes_; }
    const uint8_t* range(size_t offset, size_t bytes) const {
        if (offset > size_ || bytes > size_ - offset) throw std::runtime_error("Truncated input file");
        return bytes_ + offset;
    }

private:
    size_t size_;
    const uint8_t* bytes_;
};

} // namespace nvichip
