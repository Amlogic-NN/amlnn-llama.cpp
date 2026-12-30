// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Amlogic, Inc.

// Plan helpers: enum conversions, digest and path (see graph.h, plan_conv.h).
//
// The serializer itself lives in graph.cpp, where the node and tensor slots are
// complete.

#include "plan.h"

#include "plan_conv.h"

#include <cstdio>
#include <fstream>
#include <sstream>

namespace ggml_adla::graph {

namespace {

namespace fb = ggml_adla::plan;

// FNV-1a 64, hex. The digest covers the serialized graph only, so it is cheap and
// the artifact bytes are bound by each node's own hash check at Init.
uint64_t fnv1a(const uint8_t * data, size_t size) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < size; i++) {
        h ^= data[i];
        h *= 1099511628211ull;
    }
    return h;
}

std::string hex64(uint64_t v) {
    char buf[24];
    std::snprintf(buf, sizeof(buf), "%016llx", (unsigned long long) v);
    return buf;
}

}  // namespace

namespace planconv {

fb::TensorKind to_fb_role(TensorRole v) {
    switch (v) {
        case TensorRole::Const:    return fb::TensorKind_Const;
        case TensorRole::Input:    return fb::TensorKind_Input;
        case TensorRole::Output:   return fb::TensorKind_Output;
        case TensorRole::Buffer:   return fb::TensorKind_Buffer;
        case TensorRole::State:    return fb::TensorKind_State;
        case TensorRole::External: return fb::TensorKind_External;
        case TensorRole::Aux:      return fb::TensorKind_Aux;
        case TensorRole::AuxRows:  return fb::TensorKind_AuxRows;
    }
    return fb::TensorKind_Buffer;
}

fb::IoKind to_fb_io_kind(IoKind v) {
    switch (v) {
        case IoKind::Tensor: return fb::IoKind_Tensor;
        case IoKind::Tokens: return fb::IoKind_Tokens;
        case IoKind::Pos:    return fb::IoKind_Pos;
        case IoKind::Mask:   return fb::IoKind_Mask;
        case IoKind::Rows:   return fb::IoKind_Rows;
        case IoKind::OutIds: return fb::IoKind_OutIds;
        case IoKind::KvPool: return fb::IoKind_KvPool;
        case IoKind::Weight: return fb::IoKind_Weight;
        case IoKind::Mode:   return fb::IoKind_Mode;
    }
    return fb::IoKind_Tensor;
}

IoKind from_fb_io_kind(fb::IoKind v) {
    switch (v) {
        case fb::IoKind_Tensor: return IoKind::Tensor;
        case fb::IoKind_Tokens: return IoKind::Tokens;
        case fb::IoKind_Pos:    return IoKind::Pos;
        case fb::IoKind_Mask:   return IoKind::Mask;
        case fb::IoKind_Rows:   return IoKind::Rows;
        case fb::IoKind_OutIds: return IoKind::OutIds;
        case fb::IoKind_KvPool: return IoKind::KvPool;
        case fb::IoKind_Weight: return IoKind::Weight;
        case fb::IoKind_Mode:   return IoKind::Mode;
    }
    return IoKind::Tensor;
}

TensorRole from_fb_role(fb::TensorKind v) {
    switch (v) {
        case fb::TensorKind_Const:    return TensorRole::Const;
        case fb::TensorKind_Input:    return TensorRole::Input;
        case fb::TensorKind_Output:   return TensorRole::Output;
        case fb::TensorKind_Buffer:   return TensorRole::Buffer;
        case fb::TensorKind_State:    return TensorRole::State;
        case fb::TensorKind_External: return TensorRole::External;
        case fb::TensorKind_Aux:      return TensorRole::Aux;
        case fb::TensorKind_AuxRows:  return TensorRole::AuxRows;
    }
    return TensorRole::Buffer;
}



}  // namespace planconv

std::string Graph::PlanDigest() const {
    const std::string bytes = SerializeToString();  // digest field left empty
    return hex64(fnv1a((const uint8_t *) bytes.data(), bytes.size()));
}

bool ReadPlanIo(const std::string & path, std::vector<PlanIo> * out, std::string * err) {
    if (!out) {
        if (err) *err = "io output is null";
        return false;
    }
    out->clear();
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        if (err) *err = "cannot open plan '" + path + "'";
        return false;
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    const std::string bytes = ss.str();
    const fb::Plan * plan = fb::GetPlan(bytes.data());
    if (!plan || !plan->graph()) {
        if (err) *err = "plan header invalid";
        return false;
    }
    const fb::Graph * g = plan->graph();
    if (g->io()) {
        for (const fb::Io * io : *g->io()) {
            if (!io || !io->tensor()) {
                if (err) *err = "plan io entry is incomplete";
                return false;
            }
            PlanIo e;
            e.is_input = io->is_input();
            e.io.tensor_name = io->tensor()->str();
            e.io.external_name = io->external() ? io->external()->str() : std::string();
            e.io.required = io->required();
            e.io.kind = planconv::from_fb_io_kind(io->kind());
            e.io.count = io->count();
            out->push_back(std::move(e));
        }
    }
    return true;
}

std::string Graph::PlanPath(const std::string & dir, const std::string & gguf_path,
                            const std::string & digest) {
    std::string base = gguf_path;
    const size_t slash = base.find_last_of('/');
    if (slash != std::string::npos) {
        base = base.substr(slash + 1);
    }
    const size_t dot = base.find_last_of('.');
    if (dot != std::string::npos) {
        base = base.substr(0, dot);
    }
    std::string out = dir;
    if (!out.empty() && out.back() != '/') {
        out.push_back('/');
    }
    out += base;
    out += '_';
    out += digest;
    out += ".plan";
    return out;
}

}  // namespace ggml_adla::graph
