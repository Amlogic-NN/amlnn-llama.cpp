// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Amlogic, Inc.

// Shared graph execution result values (runtime and host compile tools).
#ifndef GGML_ADLA_EXEC_H
#define GGML_ADLA_EXEC_H

typedef enum {
    ADLA_EXEC_NOT_HANDLED = 0, // graph not taken: the caller runs it
    ADLA_EXEC_OK          = 1,
    ADLA_EXEC_FAILED      = 2,
} adla_exec_result;

#endif
