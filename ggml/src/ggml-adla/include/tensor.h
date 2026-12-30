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
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 */


// Tensor of the ggml-adla inference graph.
//
// A tensor is a reusable memory region plus the description the scheduler binds
// by name. The graph allocates and frees the region (see TensorRole), the nodes
// only hold pointers, and every access goes through the fence pair
// begin_read/begin_write -> end_readwrite.
//
// Lifetime: the graph owns one ITensor object per region. A node that takes a
// binding calls add_ref(), and gives it back in Reset or in its destructor. A
// tensor destroyed with a non-zero count reports it: that means a node outlived
// its Reset, which is exactly the class of bug this engine exists to stop.
#ifndef ADLA_GRAPH_TENSOR_H
#define ADLA_GRAPH_TENSOR_H

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ggml_adla::graph {

/**
 * Tensor data access level:
 * CPU: 0
 * Driver: 1
 *
 * Device can only access the tensor if the access level is equal or higher than the device access level.
 */
enum class TensorAllocType : int32_t {
    Cpu = 0x000011,     // host memory owned by the graph, only accessed by the CPU
    NpuDriver = 0x001000,  // allocated by the npu driver, accessed by the CPU and driver context
    GpuDriver = 0x001100,  // allocated by the gpu driver, accessed by the CPU and driver context
    DmaBuf = 0x110000,  // dmabuf region, mapped for the host, fd for the NPU
    Const = 0,   // read-only mapping, model weights
};

enum class TensorDataType : int32_t {
    U8 = 0, I8, U16, I16, U32, I32, U64, I64, F16, F32, BF16, Blob,
};

// Who allocates the region and who frees it.
//   Const    : outside the graph (model weights), never freed here
//   Input    : graph allocates, filled by the executor from the ggml side
//   Output   : graph allocates, read by the executor
//   Buffer   : graph allocates, shared between nodes
//   State    : node allocates (kv state, GDN S/cS), graph only carries it
//   External : ggml region wrapped for the graph (kv cache), never freed here
//   Aux      : graph owned non-IO region a node receives outside its port table
//              (the graph's KV cache destination for a port output)
//   AuxRows  : graph owned per-token row index (I32) bound with an Aux region
// Aux and AuxRows are binding roles: they tell a node that the tensor in its
// BindPorts list is not an artifact IO port. The storage of such a tensor stays
// graph owned, so the two roles count as owned and allocated by the graph.
enum class TensorRole : int32_t {
    Const = 0, Input, Output, Buffer, State, External, Aux, AuxRows,
};

constexpr bool tensor_role_aux(TensorRole role) {
    return role == TensorRole::Aux || role == TensorRole::AuxRows;
}

constexpr size_t tensor_element_size(TensorDataType type) {
    switch (type) {
        case TensorDataType::U8:
        case TensorDataType::I8:  return 1;
        case TensorDataType::U16:
        case TensorDataType::I16:
        case TensorDataType::F16:
        case TensorDataType::BF16: return 2;
        case TensorDataType::U32:
        case TensorDataType::I32:
        case TensorDataType::F32: return 4;
        case TensorDataType::U64:
        case TensorDataType::I64: return 8;
        case TensorDataType::Blob: return 0;  // shape[0] carries the byte count
    }
    return 0;
}

constexpr bool tensor_role_owned(TensorRole role) {
    return role == TensorRole::Input || role == TensorRole::Output || role == TensorRole::Buffer ||
           tensor_role_aux(role);
}

constexpr bool tensor_role_freed_by_graph(TensorRole role) {
    return tensor_role_owned(role);
}

constexpr bool tensor_role_filled_by_graph(TensorRole role) {
    return role == TensorRole::Input || role == TensorRole::Output || role == TensorRole::Buffer ||
           tensor_role_aux(role);
}

// Element count, row-major. Not constexpr: the shape arrives as a vector.
size_t tensor_element_count(const std::vector<int32_t> & shape);
size_t tensor_byte_size(TensorDataType type, const std::vector<int32_t> & shape);

struct TensorSync {
    uint64_t written_gen = 0;  // generation of the last write
    uint64_t read_gen    = 0;  // generation of the last read
    bool     locked      = false;
};

// Number of TensorDataType values, for the negotiation request array in node.h.
constexpr size_t kTensorDataTypeCount = static_cast<size_t>(TensorDataType::Blob) + 1;

// access_type is an OR of the TensorAllocType values, not of bit positions: the
// graph asks (mask & value) > 0 to know whether a region kind is acceptable.
// NPU nodes that directly read or write a region report kTensorAccessDmaBuf;
// CPU (NEON) nodes and CPU-only tensors report kTensorAccessEvery.
constexpr uint32_t kTensorAccessDmaBuf = 0x110000u;
static_assert(kTensorAccessDmaBuf == static_cast<uint32_t>(TensorAllocType::DmaBuf),
              "DmaBuf mask drifted from 0x110000");
constexpr uint32_t kTensorAccessEvery = 0x111111u;
static_assert((kTensorAccessEvery & static_cast<uint32_t>(TensorAllocType::Cpu)) > 0 &&
              (kTensorAccessEvery & static_cast<uint32_t>(TensorAllocType::NpuDriver)) > 0 &&
              (kTensorAccessEvery & static_cast<uint32_t>(TensorAllocType::GpuDriver)) > 0 &&
              (kTensorAccessEvery & static_cast<uint32_t>(TensorAllocType::DmaBuf)) > 0,
              "CPU access mask must cover every allocator");

constexpr uint32_t tensor_access_mask(TensorAllocType type) {
    return static_cast<uint32_t>(type);
}

constexpr bool tensor_access_allows(uint32_t mask, TensorAllocType type) {
    return (mask & tensor_access_mask(type)) > 0;
}

// Const is a supplied read-only mapping (model weights), not an allocator the
// graph negotiates. A Const-role tensor is readable by every node. Every other
// region kind must be accepted by the node's access mask.
constexpr bool tensor_access_allows_alloc(uint32_t mask, TensorAllocType alloc, TensorRole role) {
    if (alloc == TensorAllocType::Const) {
        return role == TensorRole::Const;
    }
    return tensor_access_allows(mask, alloc);
}

class ITensor {
public:
    ITensor(std::string name, TensorDataType type, std::vector<int32_t> shape,
            TensorAllocType alloc, TensorRole role);
    virtual ~ITensor();

    ITensor(const ITensor &) = delete;
    ITensor & operator=(const ITensor &) = delete;
    ITensor(ITensor && other) = delete;
    ITensor & operator=(ITensor && other) = delete;

    const std::string & name() const { return name_; }
    TensorDataType type() const { return type_; }
    TensorRole role() const { return role_; }
    TensorAllocType alloc_type() const { return alloc_; }
    const std::vector<int32_t> & shape() const { return shape_; }
    size_t bytes() const { return bytes_; }
    size_t elements() const { return tensor_element_count(shape_); }
    const TensorSync & sync() const { return sync_; }

    // Reference count, see the header comment.
    int32_t refs() const { return refs_; }
    void add_ref() { ++refs_; }
    void release_ref() { if (refs_ > 0) --refs_; }

    // Graph side. Resize keeps the region if it already covers the new size.
    virtual bool resize(const std::vector<int32_t> & shape) = 0;
    // Region address and the fd for the NPU side, 0 bytes / -1 when absent.
    virtual void * region() = 0;
    virtual const void * region() const = 0;
    virtual int fd() const { return -1; }

    // Sub-slice of this region: a view with a byte offset and a length, owned by
    // the parent. Read and write pointers are offset for the caller. The fd of a
    // slice is -1 on purpose: an fd consumer applies the offset itself, because
    // only the node knows the layout it hands to the device.
    ITensor * slice(size_t offset_bytes, size_t size_bytes);

    bool is_slice() const { return parent_ != nullptr; }
    ITensor * parent() const { return parent_; }
    size_t slice_offset() const { return slice_offset_; }

    // Fence. The pointer stays valid until end_readwrite(). Virtual so a
    // dmabuf tensor can add its sync around the access; every override calls the
    // note_* helpers below, which hold the bookkeeping in one place.
    virtual const void * begin_read(uint64_t gen);
    virtual void * begin_write(uint64_t gen);
    virtual void end_readwrite();

protected:
    // Region address the fence hands out, nullptr when the region is absent.
    virtual void * fence_region() const = 0;
    // dma-buf hooks, no-ops for a host region.
    virtual bool fence_acquire(bool write) { (void) write; return true; }
    virtual void fence_release(bool write) { (void) write; }

    void note_read(uint64_t gen);
    void note_write(uint64_t gen);
    void note_end();

    std::string          name_;
    TensorDataType       type_;
    TensorAllocType      alloc_;
    TensorRole           role_;
    std::vector<int32_t> shape_;
    size_t               bytes_ = 0;
    TensorSync           sync_;
    int32_t              refs_ = 0;
    ITensor *            parent_ = nullptr;   // set on a slice
    size_t               slice_offset_ = 0;
};

// RAII reference. Nodes store these in Init and drop them in Reset.
class TensorRef {
public:
    TensorRef() = default;
    explicit TensorRef(ITensor * tensor) : tensor_(tensor) { if (tensor_) tensor_->add_ref(); }
    ~TensorRef() { reset(); }
    TensorRef(const TensorRef & other) : tensor_(other.tensor_) { if (tensor_) tensor_->add_ref(); }
    TensorRef & operator=(const TensorRef & other) {
        if (this != &other) { reset(); tensor_ = other.tensor_; if (tensor_) tensor_->add_ref(); }
        return *this;
    }
    TensorRef(TensorRef && other) noexcept : tensor_(other.tensor_) { other.tensor_ = nullptr; }
    TensorRef & operator=(TensorRef && other) noexcept {
        if (this != &other) { reset(); tensor_ = other.tensor_; other.tensor_ = nullptr; }
        return *this;
    }
    void reset() { if (tensor_) { tensor_->release_ref(); tensor_ = nullptr; } }
    ITensor * get() const { return tensor_; }
    ITensor * operator->() const { return tensor_; }
    explicit operator bool() const { return tensor_ != nullptr; }

private:
    ITensor * tensor_ = nullptr;
};

// Host region. The graph frees it in the destructor when the role owns it.
class HostTensor final : public ITensor {
public:
    HostTensor(std::string name, TensorDataType type, std::vector<int32_t> shape, TensorRole role);
    ~HostTensor() override;

    bool resize(const std::vector<int32_t> & shape) override;
    void * region() override { return data_; }
    const void * region() const override { return data_; }

protected:
    void * fence_region() const override { return data_; }

private:
    uint8_t * data_ = nullptr;
    size_t    capacity_ = 0;
};

// dmabuf region: host mapping plus the fd the NPU nodes bind.
class DmaTensor final : public ITensor {
public:
    // Wrap a dmabuf fd: the mapping and the fence ioctl live in dma_tensor.cpp.
    static std::unique_ptr<DmaTensor> Open(std::string name, TensorDataType type,
                                           std::vector<int32_t> shape, TensorRole role, int fd,
                                           size_t bytes);

    // Wrap a dmabuf mapping owned by someone else (the ggml KV block): the
    // graph uses the existing base pointer and fd and does not unmap or close it.
    static std::unique_ptr<DmaTensor> Borrow(std::string name, TensorDataType type,
                                             std::vector<int32_t> shape, TensorRole role, int fd,
                                             void * base, size_t bytes);

    DmaTensor(std::string name, TensorDataType type, std::vector<int32_t> shape, TensorRole role,
              int fd, void * base = nullptr, bool owned = false);
    ~DmaTensor() override;

    bool resize(const std::vector<int32_t> & shape) override;
    void * region() override { return base_; }
    const void * region() const override { return base_; }
    int fd() const override { return fd_; }

protected:
    void * fence_region() const override { return base_; }
    bool fence_acquire(bool write) override;
    void fence_release(bool write) override;

private:
    int      fd_ = -1;
    void *   base_ = nullptr;
    bool     owned_ = false;
    size_t   map_size_ = 0;
};

// Wrap a ggml region the graph must not free (weights, kv cache). The pointer
// stays owned by ggml; the tensor only carries the description and the fence.
class WrappedTensor final : public ITensor {
public:
    // alloc keeps what the plan declared, so a re-serialization round trips
    WrappedTensor(std::string name, TensorDataType type, std::vector<int32_t> shape,
                  TensorRole role, void * data, TensorAllocType alloc = TensorAllocType::Const);
    ~WrappedTensor() override;

    bool resize(const std::vector<int32_t> &) override { return false; }
    void * region() override { return data_; }
    const void * region() const override { return data_; }

protected:
    void * fence_region() const override { return data_; }

private:
    void * data_ = nullptr;
};

// A slice of a dmabuf pool for the KV cache views. It uses the ITensor slice
// accessors: parent() is the pool tensor (its fd() is the pool dmabuf) and
// slice_offset() is the byte start of this view inside the pool. fd() returns
// the pool's fd; the byte offset is slice_offset(). The fence is local: two
// views of one pool are read at the same time by the attention node and must
// not lock the pool's fence. The pool outlives the view (the graph owns both).
class PoolSliceTensor final : public ITensor {
public:
    PoolSliceTensor(std::string name, TensorDataType type, std::vector<int32_t> shape,
                    TensorRole role, ITensor * pool, size_t offset_bytes);
    ~PoolSliceTensor() override;

    bool resize(const std::vector<int32_t> &) override { return false; }
    void * region() override;
    const void * region() const override;
    // The dmabuf is the pool's; the byte offset is slice_offset().
    int fd() const override;

protected:
    void * fence_region() const override;

private:
    ITensor * pool_ = nullptr;
};

// A view inside a parent region. The parent outlives it: a slice adds a reference
// on creation and drops it in the destructor, and its fence forwards to the parent
// so generation checks and dmabuf sync stay in one place.
class SliceTensor final : public ITensor {
public:
    SliceTensor(ITensor * parent, size_t offset_bytes, size_t size_bytes);
    ~SliceTensor() override;

    bool resize(const std::vector<int32_t> &) override { return false; }
    void * region() override;
    const void * region() const override;
    int fd() const override { return -1; }

protected:
    void * fence_region() const override { return const_cast<SliceTensor *>(this)->region(); }
    bool fence_acquire(bool write) override;
    void fence_release(bool write) override;

private:
    ITensor * parent_ = nullptr;
    size_t    offset_ = 0;
};

}  // namespace ggml_adla::graph

#endif
