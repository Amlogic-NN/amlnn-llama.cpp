// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Amlogic, Inc.

// dmabuf tensor: allocation, mapping and the dma-buf fence ioctl.
//
// A dmabuf is a file descriptor backed by the DMA heaps; the tensor either imports
// an existing descriptor or allocates one from /dev/dma_heap. The CPU access must be
// bracketed by fences: START with the read and write access bits before the first
// CPU touch, END with the same bits after the last one. The driver only waits for the
// device side when both bits are set, so a read-only fence is not enough.

#include "ggml-adla-log.h"

#include "tensor.h"

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <linux/dma-buf.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#if defined(__has_include)
#  if __has_include(<linux/dma-heap.h>)
#    include <linux/dma-heap.h>
#    define ADLA_HAVE_DMA_HEAP_H 1
#  endif
#endif

#ifndef ADLA_HAVE_DMA_HEAP_H
// Older headers do not ship the heap interface: the layout is stable, define it
// here so the build works on any kernel headers.
struct dma_heap_allocation_data {
    uint64_t len;
    uint32_t fd;
    uint32_t fd_flags;
    uint64_t heap_flags;
};
#  define DMA_HEAP_IOC_MAGIC 'H'
#  define DMA_HEAP_IOCTL_ALLOC _IOWR(DMA_HEAP_IOC_MAGIC, 0x0, struct dma_heap_allocation_data)
#endif

namespace ggml_adla::graph {

namespace {


constexpr size_t kPageSize  = 4096;
constexpr size_t kPageMask  = kPageSize - 1;

// Round up to a page boundary and keep one spare page: an exact multiple still grows
// by a page, so the tail of a region is never shared with the next allocation.
size_t page_align(size_t value) {
    return ((value + kPageMask) & (~kPageMask)) + (value & kPageMask ? 0 : kPageSize);
}

// A dmabuf lives in one of the heaps; system-uncached keeps the CPU mapping out of
// the cache, which is the safe default for buffers the NPU writes. The fence then
// only has to order the access, not flush a cache line range.
int dma_heap_alloc(size_t bytes) {
    static const char * nodes[] = {
        "/dev/dma_heap/system-uncached",
        "/dev/dma_heap/system",
    };
    for (const char * node : nodes) {
        const int heap = ::open(node, O_RDWR | O_CLOEXEC);
        if (heap < 0) {
            continue;
        }
        struct dma_heap_allocation_data data = {};
        data.len = page_align(bytes);
        data.fd_flags = O_RDWR | O_CLOEXEC;
        int fd = -1;
        if (::ioctl(heap, DMA_HEAP_IOCTL_ALLOC, &data) == 0) {
            fd = (int) data.fd;
        }
        ::close(heap);
        if (fd >= 0) {
            return fd;
        }
    }
    return -1;
}

bool dma_buf_sync(int fd, uint64_t flags) {
    struct dma_buf_sync sync = {};
    sync.flags = flags;
    return ::ioctl(fd, DMA_BUF_IOCTL_SYNC, &sync) == 0;
}

}  // namespace

DmaTensor::DmaTensor(std::string name, TensorDataType type, std::vector<int32_t> shape,
                     TensorRole role, int fd, void * base, bool owned)
    : ITensor(std::move(name), type, std::move(shape), TensorAllocType::DmaBuf, role),
      fd_(fd), base_(base), owned_(owned) {
    map_size_ = page_align(bytes_);
}

DmaTensor::~DmaTensor() {
    if (map_size_ > 0 && base_ && base_ != MAP_FAILED) {
        ::munmap(base_, map_size_);
    }
    if (owned_ && fd_ >= 0) {
        ::close(fd_);
    }
}

std::unique_ptr<DmaTensor> DmaTensor::Borrow(std::string name, TensorDataType type,
                                             std::vector<int32_t> shape, TensorRole role, int fd,
                                             void * base, size_t bytes) {
    if (fd < 0 || base == nullptr || bytes == 0) {
        return nullptr;
    }
    auto out = std::unique_ptr<DmaTensor>(
        new DmaTensor(std::move(name), type, std::move(shape), role, fd, base, false));
    out->bytes_ = bytes;
    out->map_size_ = 0;   // borrowed mapping: never unmap in the destructor
    return out;
}

std::unique_ptr<DmaTensor> DmaTensor::Open(std::string name, TensorDataType type,
                                           std::vector<int32_t> shape, TensorRole role, int fd,
                                           size_t bytes) {
    const size_t size = page_align(bytes ? bytes : tensor_byte_size(type, shape));
    if (size == 0) {
        return nullptr;
    }
    bool owned = false;
    if (fd < 0) {
        fd = dma_heap_alloc(size);
        if (fd < 0) {
            ADLA_LOG_ERROR("ADLA-graph: dma heap alloc of %zu B failed: %s\n", size,
                         std::strerror(errno));
            return nullptr;
        }
        owned = true;
    }
    void * base = ::mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (base == MAP_FAILED) {
        ADLA_LOG_ERROR("ADLA-graph: mmap(fd=%d, %zu) failed: %s\n", fd, size,
                     std::strerror(errno));
        if (owned) {
            ::close(fd);
        }
        return nullptr;
    }
    auto out = std::unique_ptr<DmaTensor>(
        new DmaTensor(std::move(name), type, std::move(shape), role, fd, base, owned));
    out->bytes_ = bytes ? bytes : size;   // logical size, what the caller asked for
    out->map_size_ = size;                // the mapping covers the aligned region
    return out;
}

bool DmaTensor::resize(const std::vector<int32_t> & shape) {
    if (tensor_byte_size(type_, shape) > map_size_) {
        return false;
    }
    shape_ = shape;
    bytes_ = tensor_byte_size(type_, shape_);
    return true;
}

bool DmaTensor::fence_acquire(bool write) {
    if (fd_ < 0) {
        return false;
    }
    // The direction picks the fence: a CPU write publishes to the device, a CPU read
    // invalidates what the device wrote. They are not the same barrier.
    const uint64_t dir = write ? DMA_BUF_SYNC_WRITE : DMA_BUF_SYNC_READ;
    return dma_buf_sync(fd_, DMA_BUF_SYNC_START | dir);
}

void DmaTensor::fence_release(bool write) {
    if (fd_ < 0) {
        return;
    }
    const uint64_t dir = write ? DMA_BUF_SYNC_WRITE : DMA_BUF_SYNC_READ;
    dma_buf_sync(fd_, DMA_BUF_SYNC_END | dir);
}

}  // namespace ggml_adla::graph
