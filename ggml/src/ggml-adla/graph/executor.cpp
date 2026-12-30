// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Amlogic, Inc.

// Execution engine: input fill, node run in order, output publish (see executor.h).

#include "ggml-adla-log.h"

#include "executor.h"

#include <cstdio>

namespace ggml_adla::graph {

Executor::Executor() = default;

Executor::~Executor() = default;

bool Executor::Attach(Graph * graph) {
    if (!graph || !graph->bound()) {
        ADLA_LOG_ERROR("ADLA-graph: executor needs a bound graph\n");
        return false;
    }
    graph_ = graph;
    return true;
}

void Executor::SetBridge(IGraphBridge * bridge) {
    bridge_ = bridge;
}

bool Executor::fill_inputs() {
    if (!bridge_) {
        return true;  // a graph whose inputs the caller already filled
    }
    for (const GraphIo & io : graph_->inputs()) {
        // Non-Tensor IO kinds are packed and attached by the runtime; only a
        // caller-supplied bridge reads Tensor inputs.
        if (io.kind != IoKind::Tensor) {
            continue;
        }
        ITensor * t = graph_->Find(io.tensor_name);
        if (!t) {
            if (io.required) {
                ADLA_LOG_ERROR("ADLA-graph: input tensor '%s' is missing\n",
                             io.tensor_name.c_str());
                return false;
            }
            continue;
        }
        if (!bridge_->Read(io, t->region(), t->bytes())) {
            ADLA_LOG_ERROR("ADLA-graph: input read failed for '%s'\n", io.tensor_name.c_str());
            return false;
        }
        bridge_->SyncIn(io);
    }
    return true;
}

bool Executor::publish_outputs() {
    if (!bridge_) {
        return true;
    }
    for (const GraphIo & io : graph_->outputs()) {
        const ITensor * t = graph_->Find(io.tensor_name);
        if (!t) {
            if (io.required) {
                return false;
            }
            continue;
        }
        if (!bridge_->Write(io, t->region(), t->bytes())) {
            ADLA_LOG_ERROR("ADLA-graph: output write failed for '%s'\n",
                         io.tensor_name.c_str());
            return false;
        }
        bridge_->SyncOut(io);
    }
    return true;
}

bool Executor::Run(int32_t batch, int32_t n_tokens, int32_t end_step, bool new_sequence,
                   int32_t start_step, bool publish) {
    if (!graph_) {
        return false;
    }
    if (graph_->faulted()) {
        ADLA_LOG_ERROR("ADLA-graph: run refused, the graph is in a failed state\n");
        return false;
    }
    const std::vector<Step> & steps = graph_->steps();
    // A step graph can mix batches (a prefill stack at M, a one-token LM head
    // at 1). Only an order graph switches every node to one batch.
    if (steps.empty() && batch != 0 && !graph_->ChangeBatch(batch)) {
        return false;
    }
    const uint64_t gen = graph_->next_generation();
    const int32_t run_batch = batch != 0 ? batch : graph_->batch();

    if (!fill_inputs()) {
        return false;
    }

    RunExtents extents;
    extents.gen = gen;
    extents.batch = run_batch;
    extents.n_tokens = n_tokens > 0 ? n_tokens : run_batch;
    extents.clip_to_batch = true;
    extents.new_sequence = new_sequence;
    const bool full_run = end_step < 0 || (size_t) end_step >= steps.size();
    if (!steps.empty()) {
        const size_t count = full_run ? steps.size() : (size_t) end_step;
        const size_t first = start_step > 0 ? (size_t) start_step : 0;
        for (size_t i = first; i < count; i++) {
            const Step & step = steps[i];
            const int32_t step_batch = step.batch > 0 ? step.batch : batch;
            if (step_batch != 0 && !step.node->ChangeBatch(step_batch)) {
                ADLA_LOG_ERROR("ADLA-graph: node '%s' refused batch %d\n",
                             step.node->name().c_str(), (int) step_batch);
                return false;
            }
            extents.batch = step_batch != 0 ? step_batch : extents.batch;
            if (!run_node(step.node, step.phase, extents)) {
                return false;
            }
        }
    } else {
        extents.batch = graph_->batch();
        for (IComputeNode * node : graph_->order()) {
            if (!run_node(node, 0, extents)) {
                return false;
            }
        }
    }
    if (publish && start_step == 0 && full_run && !publish_outputs()) {
        return false;
    }
    return true;
}

bool Executor::run_node(IComputeNode * node, int32_t phase, const RunExtents & extents) {
    RunExtents step = extents;
    step.phase = phase;
    if (!node) {
        ADLA_LOG_ERROR("ADLA-graph: run step with no node at gen %llu\n",
                     (unsigned long long) extents.gen);
        return false;
    }
    if (!node->Run(step)) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' Run failed at gen %llu\n",
                     node->name().c_str(), (unsigned long long) extents.gen);
        return false;
    }
    return true;
}

}  // namespace ggml_adla::graph
