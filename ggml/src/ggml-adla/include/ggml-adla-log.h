// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Amlogic, Inc.

// Logging for the ADLA backend.
#pragma once

// Two environments are supported:
//  - inside the backend: the ggml log functions are used, so the messages land in
//    the same stream as the rest of llama.cpp
//  - standalone (GGML_ADLA_LOG_STANDALONE=ON, for the node tests and the smoke
//    tools): no ggml header and no ggml symbol is needed; the macros print to
//    stderr with a one letter level tag
#if defined(GGML_ADLA_LOG_STANDALONE) && GGML_ADLA_LOG_STANDALONE
#  include <stdio.h>
#  define ADLA_LOG_SAY(tag, ...) do { fprintf(stderr, "[%s] ", tag); fprintf(stderr, __VA_ARGS__); } while (0)
#  define ADLA_LOG_ERROR(...) ADLA_LOG_SAY("E", __VA_ARGS__)
#  define ADLA_LOG_WARN(...)  ADLA_LOG_SAY("W", __VA_ARGS__)
#  define ADLA_LOG_INFO(...)  ADLA_LOG_SAY("I", __VA_ARGS__)
#else
#  include "ggml-impl.h"
#  define ADLA_LOG_ERROR(...) GGML_LOG_ERROR(__VA_ARGS__)
#  define ADLA_LOG_WARN(...)  GGML_LOG_WARN(__VA_ARGS__)
#  define ADLA_LOG_INFO(...)  GGML_LOG_INFO(__VA_ARGS__)
#endif
