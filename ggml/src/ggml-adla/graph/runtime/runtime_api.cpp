// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Amlogic, Inc.

// Graph runtime context: plan dispatch, CPU fallback and artifact namespace.
#include "runtime_api.h"

#include "ggml-adla-log.h"
#include "ggml-backend.h"

#include "plan_runtime.h"

#include <algorithm>
#include <mutex>
#include <string>

namespace {
std::mutex g_cfg_mtx;
std::string g_output_dir;
std::string g_model_name;
std::string g_arch;
}  // namespace

struct adla_graph_runtime {
    ggml_backend_t cpu = nullptr;
};

const std::string & adla_graph_runtime_output_dir() { return g_output_dir; }
const std::string & adla_graph_runtime_model_name() { return g_model_name; }
const std::string & adla_graph_runtime_arch() { return g_arch; }

adla_graph_runtime * adla_graph_runtime_open(const char * output_dir,
                                             const char * model_name,
                                             const char * arch) {
    {
        std::lock_guard<std::mutex> lk(g_cfg_mtx);
        if (output_dir && output_dir[0]) {
            g_output_dir = output_dir;
            if (g_output_dir.back() != '/') g_output_dir.push_back('/');
        }
        if (model_name && model_name[0]) g_model_name = model_name;
        if (arch && arch[0]) g_arch = arch;
    }
    return new adla_graph_runtime();
}

void adla_graph_runtime_close(adla_graph_runtime * rt) {
    if (!rt) return;
    adla_graph_plan_shutdown();
    if (rt->cpu) {
        ggml_backend_free(rt->cpu);
        rt->cpu = nullptr;
    }
    delete rt;
}

void adla_graph_runtime_set_name(adla_graph_runtime * rt, const char * model_name) {
    (void) rt;
    if (!model_name || !model_name[0]) return;
    std::lock_guard<std::mutex> lk(g_cfg_mtx);
    g_model_name = model_name;
    ADLA_LOG_INFO("ADLA: artifact prefix set to '%s'\n", model_name);
}

void adla_graph_runtime_set_arch(adla_graph_runtime * rt, const char * arch) {
    (void) rt;
    if (!arch || !arch[0]) return;
    std::lock_guard<std::mutex> lk(g_cfg_mtx);
    g_arch = arch;
}

static ggml_backend_t cpu_fallback(adla_graph_runtime * rt) {
    if (!rt) return nullptr;
    if (!rt->cpu) {
        rt->cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    }
    return rt->cpu;
}

void adla_graph_runtime_cpu_slice(adla_graph_runtime * rt, ggml_cgraph * g,
                                  int i0, int i1) {
    if (!rt || !g) return;
    ggml_backend_t cpu = cpu_fallback(rt);
    if (!cpu) return;
    i0 = std::max(0, i0);
    i1 = std::min((int) g->n_nodes, i1);
    for (int i = i0; i < i1; i++) {
        ggml_tensor * n = g->nodes[i];
        if (!n) continue;
        ggml_cgraph one;
        memset(&one, 0, sizeof(one));
        one.nodes = &n;
        one.n_nodes = 1;
        if (ggml_backend_graph_compute(cpu, &one) != GGML_STATUS_SUCCESS) {
            ADLA_LOG_ERROR("ADLA-graph: CPU fallback failed at node %d (%s)\n", i,
                           ggml_op_name(n->op));
            return;
        }
    }
}

adla_exec_result adla_graph_runtime_execute(adla_graph_runtime * rt, ggml_cgraph * g,
                                            int32_t * handled_nodes) {
    if (handled_nodes) *handled_nodes = 0;
    if (!rt || !g || g->n_nodes <= 0) return ADLA_EXEC_NOT_HANDLED;
    int32_t handled = 0;
    const adla_exec_result r = adla_graph_plan_execute(g, &handled);
    if (r == ADLA_EXEC_NOT_HANDLED) {
        adla_graph_runtime_cpu_slice(rt, g, 0, (int) g->n_nodes);
        return ADLA_EXEC_OK;
    }
    if (r == ADLA_EXEC_FAILED) return ADLA_EXEC_FAILED;
    if (handled < 0) handled = 0;
    if (handled > (int32_t) g->n_nodes) handled = (int32_t) g->n_nodes;
    if (handled < (int32_t) g->n_nodes) {
        adla_graph_runtime_cpu_slice(rt, g, handled, (int) g->n_nodes);
    }
    if (handled_nodes) *handled_nodes = handled;
    return ADLA_EXEC_OK;
}
