#include "dup_bloom_gpu.hpp"
#include "nvichip/cuda_support.cuh"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>

namespace nvichip {
namespace {

constexpr size_t TABLE_WORDS = 1ULL << 27; // 2^32 bits = 512 MiB = 2^27 uint32_t
constexpr size_t TABLE_BYTES = TABLE_WORDS * sizeof(uint32_t);
constexpr size_t TOTAL_VRAM_BYTES = 2 * TABLE_BYTES; // 1 GiB
constexpr size_t MIN_FREE_VRAM = 6ULL << 30;         // keep plenty of headroom for Bowtie2 index + aligner

// Two-phase race-free 2-table Bloom insert:
// Phase 1 atomically inserts h0 into bits0. Threads that uniquely win h0 (!had0)
// cannot be duplicates and immediately mark h1 in bits1. Threads with had0 == true
// are deferred to Phase 2 (after the grid-wide kernel boundary guarantees every
// Phase 1 bits1 update is globally visible), eliminating the two-address relaxed
// ordering race between concurrent identical reads in the same batch.
__global__ void dup_bloom_phase1_kernel(const DupHashPair* __restrict__ hashes, uint32_t n,
                                        uint32_t* __restrict__ bits0, uint32_t* __restrict__ bits1,
                                        uint32_t* __restrict__ deferred_h1,
                                        uint32_t* __restrict__ deferred_count) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    bool defer = false;
    uint32_t h1 = 0;
    if (tid < n) {
        const DupHashPair h = hashes[tid];
        h1 = h.h1;
        const uint32_t m0 = 1u << (h.h0 & 31u);
        const bool had0 = (atomicOr(&bits0[h.h0 >> 5], m0) & m0) != 0u;
        if (!had0) {
            const uint32_t m1 = 1u << (h1 & 31u);
            atomicOr(&bits1[h1 >> 5], m1);
        } else {
            defer = true;
        }
    }
    const uint32_t warp_mask = __ballot_sync(0xffffffffu, defer);
    if (!warp_mask) return;
    const uint32_t lane = threadIdx.x & 31u;
    uint32_t base = 0;
    if (lane == 0u) base = atomicAdd(deferred_count, static_cast<uint32_t>(__popc(warp_mask)));
    base = __shfl_sync(0xffffffffu, base, 0);
    if (defer) {
        const uint32_t rank = static_cast<uint32_t>(__popc(warp_mask & ((1u << lane) - 1u)));
        deferred_h1[base + rank] = h1;
    }
}

__global__ void dup_bloom_phase2_kernel(const uint32_t* __restrict__ deferred_h1,
                                        const uint32_t* __restrict__ deferred_count,
                                        uint32_t* __restrict__ bits1,
                                        unsigned long long* __restrict__ dup_count) {
    const uint32_t n = *deferred_count;
    const uint32_t stride = blockDim.x * gridDim.x;
    unsigned long long local_dups = 0;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const uint32_t h1 = deferred_h1[i];
        const uint32_t m1 = 1u << (h1 & 31u);
        if ((atomicOr(&bits1[h1 >> 5], m1) & m1) != 0u) ++local_dups;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_dups += __shfl_down_sync(0xffffffffu, local_dups, offset);
    }
    if ((threadIdx.x & 31u) == 0u && local_dups) {
        atomicAdd(dup_count, local_dups);
    }
}

class GpuDupBloom final : public DupBloom {
public:
    GpuDupBloom() {
        cuda_check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "dup bloom stream");
        cuda_check(cudaMalloc(&d_bits_, TOTAL_VRAM_BYTES), "dup bloom table");
        cuda_check(cudaMemsetAsync(d_bits_, 0, TOTAL_VRAM_BYTES, stream_), "zero dup bloom table");
        cuda_check(cudaMalloc(&d_dup_count_, sizeof(unsigned long long)), "dup bloom counter");
        cuda_check(cudaMemsetAsync(d_dup_count_, 0, sizeof(unsigned long long), stream_), "zero dup counter");
        cuda_check(cudaMalloc(&d_deferred_h1_, STAGE_CAP * sizeof(uint32_t)), "dup bloom deferred h1");
        cuda_check(cudaMalloc(&d_deferred_count_, sizeof(uint32_t)), "dup bloom deferred count");
        for (int i = 0; i < 2; ++i) {
            cuda_check(cudaMallocHost(&h_stage_[i], STAGE_CAP * sizeof(DupHashPair)), "dup bloom stage");
            cuda_check(cudaMalloc(&d_hashes_[i], STAGE_CAP * sizeof(DupHashPair)), "dup bloom device hashes");
            cuda_check(cudaEventCreateWithFlags(&done_[i], cudaEventDisableTiming), "dup bloom event");
        }
    }

    ~GpuDupBloom() override {
        if (stream_) cudaStreamSynchronize(stream_);
        for (int i = 0; i < 2; ++i) {
            if (done_[i]) cudaEventDestroy(done_[i]);
            if (d_hashes_[i]) cudaFree(d_hashes_[i]);
            if (h_stage_[i]) cudaFreeHost(h_stage_[i]);
        }
        if (d_deferred_count_) cudaFree(d_deferred_count_);
        if (d_deferred_h1_) cudaFree(d_deferred_h1_);
        if (d_dup_count_) cudaFree(d_dup_count_);
        if (d_bits_) cudaFree(d_bits_);
        if (stream_) cudaStreamDestroy(stream_);
    }

    void add_batch(const DupHashPair* hashes, size_t count) override {
        if (!count) return;
        total_ += count;
        for (size_t off = 0; off < count; off += STAGE_CAP) {
            const uint32_t n = static_cast<uint32_t>(std::min(STAGE_CAP, count - off));
            const int slot = slot_;
            slot_ ^= 1;
            if (submitted_[slot]) cuda_check(cudaEventSynchronize(done_[slot]), "sync dup bloom slot");
            std::memcpy(h_stage_[slot], hashes + off, n * sizeof(DupHashPair));
            cuda_check(cudaMemcpyAsync(d_hashes_[slot], h_stage_[slot], n * sizeof(DupHashPair),
                                       cudaMemcpyHostToDevice, stream_), "upload dup hashes");
            cuda_check(cudaMemsetAsync(d_deferred_count_, 0, sizeof(uint32_t), stream_), "zero deferred count");
            constexpr uint32_t TPB = 256;
            const uint32_t blocks1 = (n + TPB - 1) / TPB;
            dup_bloom_phase1_kernel<<<blocks1, TPB, 0, stream_>>>(
                d_hashes_[slot], n, d_bits_, d_bits_ + TABLE_WORDS, d_deferred_h1_, d_deferred_count_);
            cuda_check(cudaGetLastError(), "dup_bloom_phase1_kernel");
            const uint32_t blocks2 = std::min<uint32_t>(blocks1, 512u);
            dup_bloom_phase2_kernel<<<blocks2, TPB, 0, stream_>>>(
                d_deferred_h1_, d_deferred_count_, d_bits_ + TABLE_WORDS, d_dup_count_);
            cuda_check(cudaGetLastError(), "dup_bloom_phase2_kernel");
            cuda_check(cudaEventRecord(done_[slot], stream_), "record dup bloom event");
            submitted_[slot] = true;
        }
    }

    void reset() override {
        cuda_check(cudaMemsetAsync(d_bits_, 0, TOTAL_VRAM_BYTES, stream_), "reset dup bloom table");
        cuda_check(cudaMemsetAsync(d_dup_count_, 0, sizeof(unsigned long long), stream_), "reset dup counter");
        total_ = 0;
    }

    uint64_t total_reads() const override { return total_; }

    uint64_t duplicate_reads() const override {
        unsigned long long out = 0;
        cuda_check(cudaMemcpyAsync(&out, d_dup_count_, sizeof(out), cudaMemcpyDeviceToHost, stream_), "read dup counter");
        cuda_check(cudaStreamSynchronize(stream_), "sync dup counter");
        return static_cast<uint64_t>(out);
    }

private:
    static constexpr size_t STAGE_CAP = 524288;
    cudaStream_t stream_ = nullptr;
    uint32_t* d_bits_ = nullptr;
    unsigned long long* d_dup_count_ = nullptr;
    uint32_t* d_deferred_h1_ = nullptr;
    uint32_t* d_deferred_count_ = nullptr;
    DupHashPair* h_stage_[2]{};
    DupHashPair* d_hashes_[2]{};
    cudaEvent_t done_[2]{};
    bool submitted_[2]{};
    int slot_ = 0;
    uint64_t total_ = 0;
};

} // namespace

// Strong definition linked into GPU binaries (nvichip, test_unit).
// Host-only binaries (test_fastq) fall back to the weak symbol in native_trim.cpp.
extern "C" DupBloom* nvichip_try_create_gpu_dup_bloom() noexcept {
    try {
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
            cudaGetLastError();
            return nullptr;
        }
        size_t free_bytes = 0, total_bytes = 0;
        if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
            cudaGetLastError();
            return nullptr;
        }
        if (free_bytes < MIN_FREE_VRAM) return nullptr;
        return new GpuDupBloom();
    } catch (...) {
        cudaGetLastError();
        return nullptr;
    }
}

} // namespace nvichip
