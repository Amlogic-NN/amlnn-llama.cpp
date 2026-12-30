// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Amlogic, Inc.

// Process-wide worker pool shared by every AttnCoreNode.
//
// The first node Init acquires and starts the threads; later Init calls only
// increase the reference count. Reset and the destructor release; the last
// release joins the threads. A run only submits tasks and waits for them.
#ifndef GGML_ADLA_GRAPH_ATTN_WORKER_POOL_H
#define GGML_ADLA_GRAPH_ATTN_WORKER_POOL_H

#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

namespace ggml_adla::graph {

struct AttnWorkerTask {
    std::function<void(int)> fn;  // receives the worker id
    double cost = 1.0;
};

class AttnWorkerPool {
public:
    static AttnWorkerPool &instance();

    // Reference counted lifecycle. acquire() starts the threads on the first
    // successful call and returns false when this host cannot run the pool
    // (non-ARM or no CPU frequency information); the caller then stays on the
    // OpenMP fallback.
    bool acquire();
    void release();

    bool active() const;
    int worker_count() const;
    int big_worker_count() const;

    // Run all tasks to completion. big_share is the fraction of the cost sent
    // to the big group (prefill); big_only sends every task to the big group
    // (Q=1 decode). Calls are serialized.
    bool run(const std::vector<AttnWorkerTask> &tasks, double big_share, bool big_only);

    ~AttnWorkerPool();

    AttnWorkerPool(const AttnWorkerPool &) = delete;
    AttnWorkerPool &operator=(const AttnWorkerPool &) = delete;

private:
    AttnWorkerPool();
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace ggml_adla::graph

#endif  // GGML_ADLA_GRAPH_ATTN_WORKER_POOL_H
