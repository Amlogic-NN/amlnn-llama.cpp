// SPDX-License-Identifier: MIT
/*
 * Copyright (c) 2026 The ggml authors
 * Portions Copyright (c) 2026 Amlogic, Inc.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to
 * deal in the Software without restriction without limitation the rights to
 * use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

#include "ggml-adla-dmabuf.h"
#include "ggml-adla-log.h"

#include "ggml-impl.h"

#include <atomic>
#include <cerrno>
#include <unistd.h>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

#ifndef O_CLOEXEC
#define O_CLOEXEC 0
#endif

// dma_heap ABI, kept local so the port still builds against platform headers
// that predate linux/dma-heap.h.
struct adla_dma_heap_alloc {
    uint64_t len;
    uint32_t fd;
    uint32_t fd_flags;
    uint64_t heap_flags;
};

#define ADLA_DMA_HEAP_IOCTL_BASE  'H'
#define ADLA_DMA_HEAP_IOCTL_ALLOC _IOWR(ADLA_DMA_HEAP_IOCTL_BASE, 0, struct adla_dma_heap_alloc)

#define ADLA_DMABUF_HEAP "/dev/dma_heap/system"

namespace {

struct pool_entry {
    int      fd   = -1;
    uint32_t size = 0;
    bool     used = false;
};

std::mutex              g_mtx;
std::vector<pool_entry> g_entries;
int64_t                 g_std_open    = 0;  // standalone fds not yet closed

// Set after the heap refuses an allocation: the sessions then use the
// amlnn_alloc_dma_mem path for the rest of the process.
bool g_unavailable = false;

// 64-bit variant for the standalone buffer path: the ioctl length field is
// u64 and mmap takes size_t, so a >4 GiB buffer works as long as the size is
// never narrowed to 32 bits.
int heap_alloc64(size_t bytes) {
    const int heap_fd = open(ADLA_DMABUF_HEAP, O_RDWR | O_CLOEXEC);
    if (heap_fd < 0) {
        ADLA_LOG_WARN("ADLA-dmabuf: cannot open %s: %s\n", ADLA_DMABUF_HEAP, strerror(errno));
        return -1;
    }
    adla_dma_heap_alloc data;
    memset(&data, 0, sizeof(data));
    data.len      = bytes;
    data.fd_flags = O_CLOEXEC | O_RDWR;
    const int ret = ioctl(heap_fd, ADLA_DMA_HEAP_IOCTL_ALLOC, &data);
    close(heap_fd);
    if (ret < 0) {
        ADLA_LOG_WARN("ADLA-dmabuf: DMA_HEAP_IOCTL_ALLOC(%zu) failed: %s\n", bytes, strerror(errno));
        return -1;
    }
    return (int) data.fd;
}

int heap_alloc(uint32_t bytes) {
    const int heap_fd = open(ADLA_DMABUF_HEAP, O_RDWR | O_CLOEXEC);
    if (heap_fd < 0) {
        ADLA_LOG_WARN("ADLA-dmabuf: cannot open %s: %s\n", ADLA_DMABUF_HEAP, strerror(errno));
        return -1;
    }
    adla_dma_heap_alloc data;
    memset(&data, 0, sizeof(data));
    data.len      = bytes;
    data.fd_flags = O_CLOEXEC | O_RDWR;
    const int ret = ioctl(heap_fd, ADLA_DMA_HEAP_IOCTL_ALLOC, &data);
    close(heap_fd);
    if (ret < 0) {
        ADLA_LOG_WARN("ADLA-dmabuf: DMA_HEAP_IOCTL_ALLOC(%u) failed: %s\n", bytes, strerror(errno));
        return -1;
    }
    return (int) data.fd;
}

} // namespace

uint32_t adla_dmabuf_page_align(uint32_t bytes) {
    return (bytes + 0xFFFu) & ~0xFFFu;
}

// Page-align a size that does not fit 32 bits (standalone buffers only).
static size_t page_align64(size_t bytes) {
    return (bytes + 0xFFFu) & ~(size_t) 0xFFF;
}

bool adla_dmabuf_enabled() {
    return !g_unavailable;
}

void adla_dmabuf_disable() {
    std::lock_guard<std::mutex> lk(g_mtx);
    g_unavailable = true;
}

bool adla_dmabuf_buft_enabled() {
    return adla_dmabuf_enabled();
}

// ---------------------------------------------------------------------------
// dma-buf budget
//
// Every fd this process maps is dma-heap memory, i.e. resident RAM. A runaway
// request (a garbage tensor extent, a retry loop after a failed NPU init) used
// to take the whole board down through the OOM killer before anyone could see
// the size, so all three allocation paths go through one byte budget and an
// over-cap request is refused with the size it asked for. Cap: half of RAM.
// ---------------------------------------------------------------------------
static std::atomic<uint64_t> g_dmabuf_bytes { 0 };

static uint64_t dmabuf_cap_bytes() {
    static const uint64_t cap = []() -> uint64_t {
        // Hard ceiling: the NPU drives 33 address lines, so all device memory
        // it can reach (model weights included) has to fit in 8 GiB.
        const uint64_t limit = 8ull << 30;
        const long pages = sysconf(_SC_PHYS_PAGES);
        const long psize = sysconf(_SC_PAGESIZE);
        const uint64_t total = (pages > 0 && psize > 0)
                             ? (uint64_t) pages * (uint64_t) psize : 0;
        const uint64_t half = total ? total / 2 : limit;
        return half < limit ? half : limit;
    }();
    return cap;
}

static bool dmabuf_budget_take(size_t bytes, const char * what) {
    const uint64_t cap = dmabuf_cap_bytes();
    uint64_t cur = g_dmabuf_bytes.load(std::memory_order_relaxed);
    for (;;) {
        if (cur + bytes > cap) {
            GGML_LOG_ERROR("ADLA-dmabuf: %s of %zu bytes refused: budget %llu of %llu MiB "
                           "already in use\n", what, bytes,
                           (unsigned long long) (cur >> 20), (unsigned long long) (cap >> 20));
            return false;
        }
        if (g_dmabuf_bytes.compare_exchange_weak(cur, cur + bytes,
                                                 std::memory_order_relaxed)) {
            return true;
        }
    }
}

static void dmabuf_budget_give(size_t bytes) {
    g_dmabuf_bytes.fetch_sub(bytes, std::memory_order_relaxed);
}

uint64_t adla_dmabuf_bytes_in_use() { return g_dmabuf_bytes.load(std::memory_order_relaxed); }

static uint64_t g_live_fds     = 0;   // dma-buf fds this process holds

// Installed once per process, whichever allocator runs first.
static void dmabuf_install_exit_audit() {
    static std::once_flag atexit_once;
    std::call_once(atexit_once, []() { std::atexit(adla_dmabuf_pool_shutdown); });
}

int adla_dmabuf_acquire(uint32_t bytes) {
    if (!adla_dmabuf_enabled()) return -1;
    const uint32_t want = adla_dmabuf_page_align(bytes);
    if (want == 0) return -1;

    std::lock_guard<std::mutex> lk(g_mtx);

    // Smallest free entry that fits, so a later big request still finds room.
    int best = -1;
    for (size_t i = 0; i < g_entries.size(); i++) {
        const pool_entry & e = g_entries[i];
        if (e.used || e.size < want) continue;
        if (best < 0 || e.size < g_entries[best].size) best = (int) i;
    }
    if (best >= 0) {
        g_entries[best].used = true;
        return g_entries[best].fd;
    }

    if (!dmabuf_budget_take(want, "pool_acquire")) return -1;
    const int fd = heap_alloc(want);
    if (fd < 0) {
        dmabuf_budget_give(want);
        g_unavailable = true;
        return -1;
    }
    pool_entry e;
    e.fd   = fd;
    e.size = want;
    e.used = true;
    g_entries.push_back(e);
    g_live_fds++;
    dmabuf_install_exit_audit();
    return fd;
}

bool adla_dmabuf_pooled(int fd) {
    if (fd < 0) return false;
    std::lock_guard<std::mutex> lk(g_mtx);
    for (const pool_entry & e : g_entries) if (e.fd == fd) return true;
    return false;
}

void adla_dmabuf_release(int fd) {
    if (fd < 0) return;
    std::lock_guard<std::mutex> lk(g_mtx);
    for (pool_entry & e : g_entries) {
        if (e.fd == fd) {
            e.used = false;
            return;
        }
    }
    ADLA_LOG_WARN("ADLA-dmabuf: release of unknown fd=%d\n", fd);
}

void adla_dmabuf_pool_shutdown() {
    std::lock_guard<std::mutex> lk(g_mtx);
    {
        size_t   lent = 0;
        uint64_t pool_bytes = 0;
        for (const pool_entry & e : g_entries) {
            if (e.used) lent++;
            pool_bytes += e.size;
        }
        // All of these must be zero at exit. Only report when something is
        // left, so a clean run stays silent and a leak is loud in a release log.
        const bool leak = g_live_fds != 0 || adla_dmabuf_bytes_in_use() != 0 ||
                          g_std_open != 0 || lent != 0;
        if (leak) {
            GGML_LOG_WARN("ADLA-dmabuf: LEAK at exit: live_fds=%llu budget_in_use=%.1f MiB "
                          "standalone_open=%lld pool_lent=%zu pool_bytes=%.1f MiB\n",
                          (unsigned long long) g_live_fds,
                          (double) adla_dmabuf_bytes_in_use() / 1048576.0,
                          (long long) g_std_open, lent,
                          (double) pool_bytes / 1048576.0);
        }
    }
    if (g_entries.empty()) return;
    for (pool_entry & e : g_entries) {
        if (e.fd >= 0) {
            close(e.fd);
            dmabuf_budget_give(e.size);
            if (g_live_fds > 0) g_live_fds--;
        }
        e.fd = -1;
    }
    g_entries.clear();
}

int adla_dmabuf_map_alloc(size_t size, int * fd_out, void ** base_out) {
    if (fd_out)   *fd_out   = -1;
    if (base_out) *base_out = nullptr;
    if (!adla_dmabuf_buft_enabled() || size == 0) return -1;
    // The size must stay 64-bit end to end: narrowing it to u32 gave a 287 MiB
    // buffer for a 4.27 GiB request while the caller recorded the full size, and
    // the allocator then placed tensors past the mapping.
    const size_t bytes = page_align64(size);
    if (!dmabuf_budget_take(bytes, "map_alloc")) return -1;
    const int fd = heap_alloc64(bytes);
    if (fd < 0) {
        dmabuf_budget_give(bytes);
        g_unavailable = true;
        return -1;
    }
    void * base = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (base == MAP_FAILED) {
        ADLA_LOG_WARN("ADLA-dmabuf: mmap(%zu) failed: %s\n", bytes, strerror(errno));
        close(fd);
        dmabuf_budget_give(bytes);
        return -1;
    }
    if (fd_out)   *fd_out   = fd;
    if (base_out) *base_out = base;
    dmabuf_install_exit_audit();
    g_live_fds++;
    {
        std::lock_guard<std::mutex> lk(g_mtx);
        g_std_open++;
    }
    return 0;
}

void adla_dmabuf_map_free(int fd, void * base, size_t size) {
    if (size) dmabuf_budget_give(page_align64(size));
    if (fd >= 0) g_live_fds--;
    if (base && base != MAP_FAILED) munmap(base, page_align64(size));
    if (fd >= 0) {
        close(fd);
        std::lock_guard<std::mutex> lk(g_mtx);
        g_std_open--;
    }
}

int adla_dmabuf_alloc_fd(size_t size) {
    if (!adla_dmabuf_enabled() || size == 0) return -1;
    if (!dmabuf_budget_take(page_align64(size), "alloc_fd")) return -1;
    const int fd = heap_alloc64(page_align64(size));
    if (fd < 0) {
        dmabuf_budget_give(page_align64(size));
        g_unavailable = true;
        return -1;
    }
    std::lock_guard<std::mutex> lk(g_mtx);
    g_std_open++;
    dmabuf_install_exit_audit();
    g_live_fds++;
    return fd;
}

void adla_dmabuf_close_fd(int fd, size_t bytes) {
    if (bytes) dmabuf_budget_give(page_align64(bytes));
    if (fd < 0) return;
    g_live_fds--;
    close(fd);
    std::lock_guard<std::mutex> lk(g_mtx);
    g_std_open--;
    // A pooled fd must not be closed through this path, but if it ever is, drop
    // the entry: the kernel recycles fd numbers and a stale entry would make the
    // next release act on a different buffer.
    for (size_t i = 0; i < g_entries.size(); i++) {
        if (g_entries[i].fd == fd) {
            GGML_LOG_WARN("ADLA-dmabuf: closing pooled fd=%d through close_fd, dropping pool entry\n", fd);
            g_entries.erase(g_entries.begin() + (long) i);
            break;
        }
    }
}

// dma-buf CPU access sync (linux/dma-buf.h): the driver's per-run cache
// maintenance covers the NPU side, but a port mapping written by the CPU and
// then read by the device needs its own flush on the heaps that are not
// coherent by construction.
struct adla_dma_buf_sync {
    uint64_t flags;
};

#define ADLA_DMA_BUF_IOCTL_SYNC _IOW('b', 2, struct adla_dma_buf_sync)
#define ADLA_DMA_BUF_SYNC_START     (1 << 0)
#define ADLA_DMA_BUF_SYNC_WRITE     (1 << 2)
#define ADLA_DMA_BUF_SYNC_END       (1 << 0)

void * adla_dmabuf_map_fd(int fd, size_t size) {
    if (fd < 0 || size == 0) return nullptr;
    void * base = mmap(nullptr, page_align64(size),
                       PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (base == MAP_FAILED) {
        ADLA_LOG_WARN("ADLA-dmabuf: mmap(fd=%d, %zu) failed: %s\n", fd, size, strerror(errno));
        return nullptr;
    }
    return base;
}

void adla_dmabuf_unmap_fd(void * base, size_t size) {
    if (base && base != MAP_FAILED) munmap(base, page_align64(size));
}

void adla_dmabuf_sync_write(int fd, void * base, size_t size) {
    if (fd < 0 || !base || base == MAP_FAILED || size == 0) return;
    // The ioctl is issued on the dma-buf fd; the argument carries the user
    // address of the buffer plus the access flags (same as the vendor sample).
    adla_dma_buf_sync sync;
    sync.flags = ADLA_DMA_BUF_SYNC_START | ADLA_DMA_BUF_SYNC_WRITE;
    if (ioctl(fd, ADLA_DMA_BUF_IOCTL_SYNC, &sync) != 0) return;
    sync.flags = ADLA_DMA_BUF_SYNC_END | ADLA_DMA_BUF_SYNC_WRITE;
    ioctl(fd, ADLA_DMA_BUF_IOCTL_SYNC, &sync);
}
