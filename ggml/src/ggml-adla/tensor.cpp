// SPDX-License-Identifier: MIT
/*
 * Copyright (c) 2026 The ggml authors
 * Portions Copyright (c) 2026 Amlogic, Inc.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to
 * deal in the Software without restriction, including without limitation the
 * rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
 * sell copies of the Software, and to permit persons to whom the Software is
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

// Tensor implementations: host memory, dmabuf mapping and wrapped ggml regions.

#include "ggml-adla-log.h"

#include "tensor.h"

// The read-side invalidate is newer than some prebuilt backends: keep the call
// optional so the graph links against either library and degrades to a plain read.


#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace ggml_adla::graph {

size_t tensor_element_count(const std::vector<int32_t> & shape) {
    size_t n = 1;
    for (int32_t d : shape) {
        if (d <= 0) {
            return 0;
        }
        n *= (size_t) d;
    }
    return shape.empty() ? 0 : n;
}

size_t tensor_byte_size(TensorDataType type, const std::vector<int32_t> & shape) {
    if (type == TensorDataType::Blob) {
        // A blob carries its byte count in shape[0].
        return shape.empty() ? 0 : (size_t) (shape[0] > 0 ? shape[0] : 0);
    }
    return tensor_element_count(shape) * tensor_element_size(type);
}

namespace {

size_t align_up(size_t value, size_t alignment) {
    if (alignment <= 1) {
        return value;
    }
    return (value + alignment - 1) / alignment * alignment;
}

// 64 bytes keeps a slice usable for the NEON kernels without per-tensor tuning.
constexpr size_t kRegionAlign = 64;

}  // namespace

ITensor::ITensor(std::string name, TensorDataType type, std::vector<int32_t> shape,
                 TensorAllocType alloc, TensorRole role)
    : name_(std::move(name)), type_(type), alloc_(alloc), role_(role), shape_(std::move(shape)) {
    bytes_ = tensor_byte_size(type_, shape_);
}

ITensor::~ITensor() {
    if (refs_ != 0) {
        ADLA_LOG_ERROR(
                     "ADLA-graph: tensor '%s' destroyed with %d live reference(s): "
                     "a node outlived its Reset\n",
                     name_.c_str(), (int) refs_);
    }
}

const void * ITensor::begin_read(uint64_t gen) {
    if (sync_.locked) {
        ADLA_LOG_ERROR("ADLA-graph: tensor '%s' read while locked\n", name_.c_str());
        return nullptr;
    }
    sync_.locked = true;
    if (!fence_acquire(false)) {
        sync_.locked = false;
        return nullptr;
    }
    note_read(gen);
    return fence_region();
}

void * ITensor::begin_write(uint64_t gen) {
    if (sync_.locked) {
        ADLA_LOG_ERROR("ADLA-graph: tensor '%s' written while locked\n", name_.c_str());
        return nullptr;
    }
    sync_.locked = true;
    if (!fence_acquire(true)) {
        sync_.locked = false;
        return nullptr;
    }
    note_write(gen);
    return fence_region();
}

void ITensor::end_readwrite() {
    if (!sync_.locked) {
        return;
    }
    fence_release(true);
    note_end();
}

void ITensor::note_read(uint64_t gen) {
    sync_.read_gen = gen;
}

void ITensor::note_write(uint64_t gen) {
    sync_.written_gen = gen;
}

void ITensor::note_end() {
    sync_.locked = false;
}

ITensor * ITensor::slice(size_t offset_bytes, size_t size_bytes) {
    if (bytes_ != 0 && offset_bytes + size_bytes > bytes_) {
        ADLA_LOG_ERROR("ADLA-graph: slice of '%s' out of range (%zu+%zu > %zu)\n",
                     name_.c_str(), offset_bytes, size_bytes, bytes_);
        return nullptr;
    }
    return new SliceTensor(this, offset_bytes, size_bytes);
}

HostTensor::HostTensor(std::string name, TensorDataType type, std::vector<int32_t> shape,
                       TensorRole role)
    : ITensor(std::move(name), type, std::move(shape), TensorAllocType::Cpu, role) {
    if (tensor_role_filled_by_graph(role_) && bytes_ > 0) {
        capacity_ = align_up(bytes_, kRegionAlign);
        data_ = (uint8_t *) std::aligned_alloc(kRegionAlign, capacity_);
        if (data_) {
            std::memset(data_, 0, capacity_);
        }
    }
}

HostTensor::~HostTensor() {
    // A region the graph handed in (Const, External, State) is not ours to free.
    if (data_ && tensor_role_freed_by_graph(role_)) {
        std::free(data_);
    }
}

bool HostTensor::resize(const std::vector<int32_t> & shape) {
    const size_t want = tensor_byte_size(type_, shape);
    if (want > capacity_) {
        if (!tensor_role_freed_by_graph(role_)) {
            return false;
        }
        uint8_t * grown = (uint8_t *) std::aligned_alloc(kRegionAlign, align_up(want, kRegionAlign));
        if (!grown) {
            return false;
        }
        std::free(data_);
        data_ = grown;
        capacity_ = align_up(want, kRegionAlign);
    }
    shape_ = shape;
    bytes_ = want;
    return true;
}

WrappedTensor::WrappedTensor(std::string name, TensorDataType type, std::vector<int32_t> shape,
                             TensorRole role, void * data, TensorAllocType alloc)
    : ITensor(std::move(name), type, std::move(shape), alloc, role), data_(data) {}

WrappedTensor::~WrappedTensor() {
    // ggml owns the region: never freed here.
}

PoolSliceTensor::PoolSliceTensor(std::string name, TensorDataType type,
                               std::vector<int32_t> shape, TensorRole role, ITensor * pool,
                               size_t offset_bytes)
    : ITensor(std::move(name), type, std::move(shape),
              pool ? pool->alloc_type() : TensorAllocType::Cpu, role),
      pool_(pool) {
    parent_ = pool;
    slice_offset_ = offset_bytes;
}

PoolSliceTensor::~PoolSliceTensor() {
    // the graph owns the pool mapping and the fd
}

void * PoolSliceTensor::region() {
    if (!pool_) {
        return nullptr;
    }
    uint8_t * base = static_cast<uint8_t *>(pool_->region());
    return base ? base + slice_offset_ : nullptr;
}

const void * PoolSliceTensor::region() const {
    return const_cast<PoolSliceTensor *>(this)->region();
}

int PoolSliceTensor::fd() const {
    return pool_ ? pool_->fd() : -1;
}

void * PoolSliceTensor::fence_region() const {
    return const_cast<PoolSliceTensor *>(this)->region();
}

SliceTensor::SliceTensor(ITensor * parent, size_t offset_bytes, size_t size_bytes)
    : ITensor(parent->name() + "/slice", parent->type(),
              { (int32_t) size_bytes }, TensorAllocType::Cpu, parent->role()),
      parent_(parent), offset_(offset_bytes) {
    parent_->add_ref();
    bytes_ = size_bytes;
    shape_ = { (int32_t) size_bytes };
}

SliceTensor::~SliceTensor() {
    if (parent_) {
        parent_->release_ref();
    }
}

void * SliceTensor::region() {
    if (!parent_) {
        return nullptr;
    }
    uint8_t * base = static_cast<uint8_t *>(parent_->region());
    return base ? base + offset_ : nullptr;
}

const void * SliceTensor::region() const {
    return const_cast<SliceTensor *>(this)->region();
}

bool SliceTensor::fence_acquire(bool write) {
    // Forward to the parent so its generation record and dmabuf sync stay in one
    // place; the parent marks itself locked for the duration.
    if (!parent_) {
        return false;
    }
    return write ? parent_->begin_write(parent_->sync().written_gen) != nullptr
                 : parent_->begin_read(parent_->sync().read_gen) != nullptr;
}

void SliceTensor::fence_release(bool write) {
    (void) write;
    if (parent_) {
        parent_->end_readwrite();
    }
}

}  // namespace ggml_adla::graph