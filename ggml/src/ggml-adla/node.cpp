// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Amlogic, Inc.

// State machine of a compute node (see node.h).

#include "ggml-adla-log.h"

#include "node.h"

#include <cstdio>

namespace ggml_adla::graph {

IComputeNode::~IComputeNode() = default;

bool IComputeNode::mark_initialized() {
    if (state_ != NodeState::Created && state_ != NodeState::Fault) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' Init in state %s\n", name().c_str(),
                     node_state_name(state_));
        return false;
    }
    state_ = NodeState::Initialized;
    return true;
}

bool IComputeNode::mark_bound(int32_t batch) {
    if (state_ != NodeState::Initialized && state_ != NodeState::Bound) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' BindPorts in state %s\n", name().c_str(),
                     node_state_name(state_));
        return false;
    }
    state_ = NodeState::Bound;
    batch_ = batch;
    return true;
}

bool IComputeNode::begin_run() {
    if (state_ != NodeState::Bound) {
        ADLA_LOG_ERROR("ADLA-graph: node '%s' Run in state %s\n", name().c_str(),
                     node_state_name(state_));
        return false;
    }
    return true;
}

void IComputeNode::mark_fault() {
    state_ = NodeState::Fault;
}

}  // namespace ggml_adla::graph
