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

#pragma once

#include <cstddef>
#include <cstdint>

// Process-level DMA-BUF pool for the ADLA NPU I/O buffers.
//
// The NPU takes externally allocated DMA-BUF memory: the caller owns an fd
// from /dev/dma_heap/system and amlnn_bind_dma_mem() maps it into a context.
// The pool owns one fd per size class and lends it to every session, so the
// per-index buffers are allocated once instead of once per nn_ctx.
//
// A missing dma_heap or an SDK without AMLNN_EXT_BUFFER_DMA_BUF falls back to
// the amlnn_alloc_dma_mem path.

// True when the dmabuf path is requested and still believed usable.
bool adla_dmabuf_enabled();

// True when the backend buffer type should allocate from dmabuf instead of the
// CPU allocator (W2).
bool adla_dmabuf_buft_enabled();

// Give up on the dmabuf path for the rest of the process (the driver refused a
// bind, or the heap is missing). Later slots use amlnn_alloc_dma_mem.
void adla_dmabuf_disable();

// Round up to the dma_heap page granularity.
uint32_t adla_dmabuf_page_align(uint32_t bytes);

// Lend a page-aligned buffer of at least `bytes`, or -1 (disabled / no heap).
int adla_dmabuf_acquire(uint32_t bytes);

// Return a buffer obtained from adla_dmabuf_acquire(). The caller must have
// unbound it from every context first.
void adla_dmabuf_release(int fd);
bool adla_dmabuf_pooled(int fd);

// Close every pooled fd. Called once the last ADLA backend is gone.
void adla_dmabuf_pool_shutdown();

// Standalone DMA-BUF for the backend buffer type (W2): the fd is owned by the
// caller and the memory is mapped into the process for CPU access. Unlike the
// pool, these buffers are long-lived and are not lent to sessions.
// Returns 0 on success, -1 when the heap is unavailable.
int adla_dmabuf_map_alloc(size_t size, int * fd_out, void ** base_out);
void adla_dmabuf_map_free(int fd, void * base, size_t size);

// Standalone DMA-BUF without a process mapping (W6): the driver maps it on
// amlnn_bind_dma_mem and the port uses that address only, so a second cached
// mapping of NPU-written state is avoided. Returns the fd or -1.
int  adla_dmabuf_alloc_fd(size_t size);
void adla_dmabuf_close_fd(int fd, size_t bytes);
// Bytes still held by the process across every dma-heap fd (budget accounting).
uint64_t adla_dmabuf_bytes_in_use(void);

// CPU mapping of an EXISTING fd (the role regions are created by
// role_region_get() without a mapping: the port normally writes them through
// the session slot's viraddr, which does not exist before the consumer binds).
// Returns null on failure.
void * adla_dmabuf_map_fd(int fd, size_t size);
void   adla_dmabuf_unmap_fd(void * base, size_t size);

// Flush the CPU writes of a mapped region to the device (DMA_BUF_IOCTL_SYNC,
// START|WRITE then END|WRITE). No-op when the kernel has no such ioctl.
void   adla_dmabuf_sync_write(int fd, void * base, size_t size);
