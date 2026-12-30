// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Amlogic, Inc.

// Memory to memory data type conversion for the graph ports.
//
// One call converts `count` elements from `in` (read only) to `out`. The pairing
// follows the negotiation rules: same type, float to float, and integer widening.
// NEON fast paths are compiled on aarch64, a portable scalar path is always there.

#ifndef ADLA_GRAPH_CONVERT_H
#define ADLA_GRAPH_CONVERT_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// The order follows TensorDataType in tensor.h.
typedef enum {
    ADLA_DT_U8 = 0,
    ADLA_DT_I8,
    ADLA_DT_U16,
    ADLA_DT_I16,
    ADLA_DT_U32,
    ADLA_DT_I32,
    ADLA_DT_U64,
    ADLA_DT_I64,
    ADLA_DT_F16,
    ADLA_DT_F32,
    ADLA_DT_BF16,
    ADLA_DT_BLOB,
    ADLA_DT_COUNT
} adla_dtype;

// 0 on success, -1 when the pair is not convertible.
int adla_convert(adla_dtype from, adla_dtype to, const void * in, void * out, size_t count);

// True when the pair needs no conversion (the caller may then copy or share).
int adla_convert_identity(adla_dtype from, adla_dtype to);

#ifdef __cplusplus
}
#endif

#endif
