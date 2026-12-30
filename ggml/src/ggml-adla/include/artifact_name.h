// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Amlogic, Inc.

/* artifact_name.h - derived .adla file names, shared by the compiler and the
 * runtime.
 *
 * One rule for every artifact: the identity of the GGUF it was built from, i.e.
 * general.name sanitised the way src/llama-model.cpp does it (anything that is
 * not alphanumeric and not '.' becomes '_'), plus the quantisation tag. The text
 * artifacts get that identity pushed in by llama.cpp through
 * adla_set_model_name(); the towers read it from their own mmproj here, so a
 * single directory holds one namespace per model instead of one per file name.
 *
 * No ggml/llama dependency beyond the gguf reader.
 */
#ifndef GGML_ADLA_ARTIFACT_NAME_H
#define GGML_ADLA_ARTIFACT_NAME_H

#include <string>

/* "<general.name>_<quant>" of one GGUF file, or "" when the file cannot be read
 * or carries no general.name. */
std::string adla_gguf_identity(const char * gguf_path);

/* "<identity>_<tag><n_pos>.adla" for a GGUF that has an identity, else
 * "<file stem>_<tag><n_pos>.adla" (the pre-identity behaviour). n_pos <= 0 drops
 * the number, which is how the multi-bucket chain artifact is named. */
std::string adla_derived_artifact_name(const char * gguf_path, const char * tag, int n_pos);

#endif /* GGML_ADLA_ARTIFACT_NAME_H */