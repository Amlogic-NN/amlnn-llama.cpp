# Building and using the ADLA backend

**EN** | [CN](ADLA_zh.md) | [README](../../README.md)

This guide covers the source layout of the ADLA backend, how to build
`ggml-adla` from this tree, and how to compile artifacts and run models on the
NPU. Performance and numerical results are in [README.md](../../README.md);
the full Chinese guide is [ADLA_zh.md](ADLA_zh.md).

## 1. Source layout

The public tree builds the ADLA backend glue, the public graph/runtime and the
llama.cpp tools from source. The model/plan compiler and the NNSDK-dependent
runtime are shipped in a separate prebuilt release package, not in Git.

Download `amlnn-prebuilt-v0.7.0-aml.tar.gz` from the release page and extract
it. Either place the resulting `prebuilt/` directory at
`ggml/src/ggml-adla/prebuilt` (auto-detected), or keep it elsewhere and pass
`-DGGML_ADLA_PREBUILT_DIR=/path/to/prebuilt`.

| Path | Contents |
|---|---|
| `ggml/src/ggml-adla/` | backend glue, graph/runtime, FlatBuffers schema and build files |
| `prebuilt/x86_64/libggml-adla-models.so` | host compiler/plan library and runtime symbols (release package) |
| `prebuilt/x86_64/libcompiler_adla.so` | ADLA Compiler3 library (release package) |
| `prebuilt/aarch64/libggml-adla-internal.a` | Linux AArch64 board runtime archive (release package) |
| `prebuilt/android64/libggml-adla-internal.a` | Android arm64 board runtime archive (release package) |
| `tools/mtmd/adla_vision.{h,cpp}` | NPU vision-tower bridge |

The x86 host build links the prebuilt compiler/model library and can compile
models. The AArch64 board build links the Linux AArch64 runtime archive only
and executes pre-generated artifacts. The Android arm64 build links the Android
archive instead; CMake selects the archive by target platform. The compiler
library (`libcompiler_adla.so`) must not be loaded in a board runtime process.

## 2. Prerequisites

- Target hardware: A311Y3 board running Armbian (Debian); x86_64 Linux hosts
  for compilation and cross builds.
- CMake 3.14 or newer, a C/C++17 compiler and Make or Ninja.
- Model formats: GGUF with Q4_0 / Q4_1 / Q8_0 weights; Q4_K is converted to
  Q4_1.
- Disk space: 1-4 GB free on the x86 host per model while compiling.
- ADLA prebuilt package: `amlnn-prebuilt-v0.7.0-aml.tar.gz` from the release
  page. It contains the x86_64 host libraries and the Linux AArch64 and Android
  arm64 runtime archives.
- NNSDK v1.3.0: `nnsdk2.h` is needed at build time; the runtime libraries
  (`libnnsdk.so`, `libadla.so`) come from the board image.
- Vulkan SDK components: headers, loader library, `glslc` and SPIRV-Headers.
  They are required even with `-DGGML_VULKAN=OFF`, because the ADLA backend
  includes the Vulkan attention sink internally.
- For cross builds: an AArch64 toolchain, target Vulkan headers and a target
  Vulkan loader (or stub), plus a host `glslc`.
- No NPU is needed on the host for compilation.

## 3. Building ggml-adla

### 3.1 Host build (x86_64)

```sh
cmake -S . -B build-x86 \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_ADLA=ON \
    -DGGML_VULKAN=OFF \
    -DGGML_ADLA_PREBUILT_DIR=/path/to/prebuilt \
    -DGGML_ADLA_NNSDK_INCLUDE_DIR=/path/to/nnsdk/include \
    -DVulkan_INCLUDE_DIR=/path/to/vulkan/include \
    -DVulkan_LIBRARY=/path/to/libvulkan.so.1 \
    -DVulkan_GLSLC_EXECUTABLE=/path/to/glslc \
    -DSPIRV-Headers_DIR=/path/to/spirv-headers/share/cmake/SPIRV-Headers

cmake --build build-x86 --target llama-cli llama-server llama-embedding llama-mtmd-cli -j
```

The host build uses `${GGML_ADLA_PREBUILT_DIR}/x86_64/libggml-adla-models.so`
and `libcompiler_adla.so`. If the package was extracted to
`ggml/src/ggml-adla/prebuilt`, `GGML_ADLA_PREBUILT_DIR` is detected
automatically. If CMake still does not find them, pass
`-DGGML_ADLA_MODELS_PREBUILT=...` or `-DGGML_ADLA_COMPILER_LIB=...`. The Vulkan
variables can be omitted when CMake finds the Vulkan SDK through the standard
environment.

Run host tools with:

```sh
export LD_LIBRARY_PATH=$PWD/build-x86/bin:/path/to/prebuilt/x86_64:$LD_LIBRARY_PATH
```

### 3.2 Board build (AArch64)

Build on the board:

```sh
cmake -S . -B build-arm \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_ADLA=ON \
    -DGGML_VULKAN=OFF \
    -DGGML_ADLA_PREBUILT_DIR=/path/to/prebuilt \
    -DGGML_ADLA_NNSDK_INCLUDE_DIR=/path/to/nnsdk/include \
    -DGGML_ADLA_NNSDK_LIB=/path/to/libnnsdk.so \
    -DVulkan_INCLUDE_DIR=/path/to/vulkan/include \
    -DVulkan_LIBRARY=/path/to/libvulkan.so.1 \
    -DVulkan_GLSLC_EXECUTABLE=/path/to/glslc \
    -DSPIRV-Headers_DIR=/path/to/spirv-headers/share/cmake/SPIRV-Headers

cmake --build build-arm --target llama-cli llama-server llama-embedding llama-mtmd-cli -j
```

The board build selects `${GGML_ADLA_PREBUILT_DIR}/aarch64/libggml-adla-internal.a`
automatically. `GGML_ADLA_NNSDK_LIB` is optional; it bakes a runtime library
path into the loader. Do not set `GGML_ADLA_MODELS_PREBUILT` for the board.

### 3.3 Cross build (x86_64 to AArch64)

```sh
cmake -S . -B build-arm \
    -DCMAKE_TOOLCHAIN_FILE=/path/to/aarch64-toolchain.cmake \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_NATIVE=OFF \
    -DGGML_ADLA=ON \
    -DGGML_VULKAN=OFF \
    -DGGML_ADLA_PREBUILT_DIR=/path/to/prebuilt \
    -DGGML_ADLA_NNSDK_INCLUDE_DIR=/path/to/nnsdk/include \
    -DVulkan_INCLUDE_DIR=/path/to/aarch64/vulkan/include \
    -DVulkan_LIBRARY=/path/to/aarch64/libvulkan.so.1 \
    -DVulkan_GLSLC_EXECUTABLE=/path/to/host/glslc \
    -DSPIRV-Headers_DIR=/path/to/SPIRV-Headers

cmake --build build-arm --target llama-cli llama-server llama-embedding llama-mtmd-cli -j
```

`Vulkan_LIBRARY` must be an AArch64 library or stub; `glslc` is a host tool.
The build runs the shader generator with the host toolchain automatically.

### 3.4 Android arm64 build

The prebuilt package contains `android64/libggml-adla-internal.a`. CMake
selects it automatically when `CMAKE_SYSTEM_NAME` is `Android`. Example with
NDK r30:

```sh
NDK=/path/to/android-ndk-r30
cmake -S . -B build-android \
    -DCMAKE_TOOLCHAIN_FILE=$NDK/build/cmake/android.toolchain.cmake \
    -DANDROID_ABI=arm64-v8a \
    -DANDROID_PLATFORM=android-28 \
    -DANDROID_ALLOW_UNDEFINED_SYMBOLS=ON \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_NATIVE=OFF \
    -DGGML_ADLA=ON \
    -DGGML_VULKAN=OFF \
    -DGGML_ADLA_PREBUILT_DIR=/path/to/prebuilt \
    -DGGML_ADLA_NNSDK_INCLUDE_DIR=/path/to/nnsdk/include \
    -DVulkan_INCLUDE_DIR=/path/to/vulkan/include \
    -DVulkan_LIBRARY=$NDK/toolchains/llvm/prebuilt/linux-x86_64/sysroot/usr/lib/aarch64-linux-android/28/libvulkan.so \
    -DVulkan_GLSLC_EXECUTABLE=/path/to/glslc \
    -DSPIRV-Headers_DIR=/path/to/SPIRV-Headers

cmake --build build-android --target llama-cli llama-server llama-mtmd-cli -j
```

Notes:

- The NDK does not ship `vulkan/vulkan.hpp`; point `Vulkan_INCLUDE_DIR` at the
  host Vulkan SDK include. The NDK sysroot provides `vulkan/vulkan.h` and
  `libvulkan.so`.
- `ANDROID_ALLOW_UNDEFINED_SYMBOLS=ON` is needed for the shared build because
  `ggml_backend_init_by_type` is resolved from `libggml.so` at runtime.
- The target Android image must provide the NNSDK runtime (`libnnsdk.so`,
  `libadla.so`). Do not set `GGML_ADLA_MODELS_PREBUILT` for Android; CMake
  rejects it.
- OpenMP links the NDK `libomp.so`; package it with the app or pass
  `-DGGML_OPENMP=OFF`.

### 3.5 CMake options

| Option | Default | Purpose |
|---|---|---|
| `GGML_ADLA` | `OFF` | enable the ADLA backend |
| `GGML_ADLA_PREBUILT_DIR` | `ggml/src/ggml-adla/prebuilt` if present, else `$GGML_ADLA_PREBUILT_DIR` | extracted prebuilt package root |
| `GGML_ADLA_NNSDK_INCLUDE_DIR` | auto-detect | directory containing `nnsdk2.h` |
| `GGML_ADLA_NNSDK_LIB` | empty | optional board `libnnsdk.so` path |
| `GGML_ADLA_MODELS_PREBUILT` | `${GGML_ADLA_PREBUILT_DIR}/x86_64/libggml-adla-models.so` on host | host compiler/model library |
| `GGML_ADLA_COMPILER_LIB` | auto-detect `${GGML_ADLA_PREBUILT_DIR}/x86_64/libcompiler_adla.so` | host Compiler3 library |
| `GGML_ADLA_INTERNAL_ARCHIVE` | `${GGML_ADLA_PREBUILT_DIR}/aarch64` or `android64` archive on target | board/Android runtime archive |
| `GGML_ADLA_SCHEMA_GEN` | `OFF` | regenerate FlatBuffers headers with `flatc` (development only) |
| `GGML_VULKAN` | `OFF` | leave off; the embedded Vulkan sink is always built |
| `GGML_NATIVE` | ON for native builds | set `OFF` for cross builds |

To rebuild only the backend library, use `cmake --build build-x86 --target ggml-adla`.

## 4. Usage

### 4.1 Generate artifacts on the x86 host

Artifacts and plans are generated on the host before running on the board.

Text model:

```sh
export GGML_ADLA_OUTPUT_DIR=/path/to/art
GGML_ADLA_COMPILE_ONLY=1 ./llama-cli -m /path/Qwen3-0.6B-Q8_0.gguf \
    -p hi -n 1 -ngl 99 --no-warmup
```

Vision model: compile the text side as above, then compile the mmproj tower
into the same output directory:

```sh
GGML_ADLA_COMPILE_ONLY=1 GGML_ADLA_OUTPUT_DIR=/path/to/art \
    ./llama-mtmd-cli -m /path/Qwen3VL-2B-Instruct-Q8_0.gguf \
    --mmproj /path/mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf \
    -p hi -n 1 -ngl 99 --no-warmup
```

The compile-only tower run exits after writing the tower artifact; it does not
load a text model or compile text artifacts. Text artifacts and the plan come
from the `llama-cli` run.

Copy the output directory to the board and point `GGML_ADLA_OUTPUT_DIR` at it.

### 4.2 Run on the board

```sh
export LD_LIBRARY_PATH=$PWD:$LD_LIBRARY_PATH
export GGML_ADLA_OUTPUT_DIR=/path/to/art

# text generation
./llama-cli -m /path/Qwen3-0.6B-Q8_0.gguf -ngl 99 -ub 256 -p "Hello" -n 64

# OpenAI-compatible server
./llama-server -m /path/Qwen3-0.6B-Q8_0.gguf -ngl 99 -ub 256 --port 8080

# embeddings
./llama-embedding -m /path/embeddinggemma-2-Q8_0.gguf -ngl 99 \
    -p "some text" -b 512 -c 512 --embd-normalize -1

# MiniCPM-V 4.7 image prompt
printf "/image /path/image.png\nDescribe the image.\n/quit\n" | \
    ./llama-mtmd-cli -m /path/MiniCPM-V-4_7-1B-Q8_0.gguf \
    --mmproj /path/mmproj-MiniCPM-V-4.7-1B-F16.gguf -ngl 99 \
    --image-max-tokens 48 -c 4096 -b 256 -ub 64 -t 4 --no-warmup
```

- Use `-ngl 99` to offload to the NPU. Do not add `-dev ADLA`: pinning the
  device list to the single accelerator removes CPU fallback for unsupported
  ops.
- Use the micro-batch size the plan was compiled for. Qwen2.5, Qwen3 and
  Qwen3-VL plans use `-ub 256`; MiniCPM-V 4.7 uses `-ub 64`. MiniCPM-V 4.7 image input
  expands to 202 tokens at 512x512, so pass `--image-max-tokens 48` (or compile
  a plan with a larger batch).
- A missing `.adla` or `.plan` is an error on the board; the board never
  compiles models.

### 4.3 Environment variables

| Variable | Meaning |
|---|---|
| `GGML_ADLA_OUTPUT_DIR` | artifact cache directory, default `./adla_output/` |
| `GGML_ADLA_MODEL_NAME` | override the cache file prefix (default: `general.name` plus the quantization from the GGUF) |
| `GGML_ADLA_COMPILE_ONLY` | host compile-only mode: generate artifacts/plan without running on the NPU |
| `GGML_ADLA_VTOWER` | run the mmproj vision tower on the NPU when its artifact exists; `0` disables it and uses the CPU tower |
| `GGML_ADLA_VTOWER_BUCKETS` | compile-time Qwen3-VL vision tower patch ladder, e.g. `1024,2304`; default `1024,2304,4096` |

### 4.4 Artifact cache

Artifacts are named `<model>_<quant>_<graph key>_....adla`, where `<model>` and
`<quant>` come from the GGUF (`general.name`, `general.file_type`). Each model
gets its own set (measured on this release; `Files` counts `.adla` artifacts,
each directory also has one `.plan`; the Qwen3.5-0.8B, Qwen3-VL-2B and
MiniCPM-V-4.7 rows include their tower artifact):

| Model | Files | Size |
|---|---|---|
| Qwen2.5-0.5B-Instruct | 26 | 725 MB |
| Qwen3-0.6B | 30 | 852 MB |
| Qwen3.5-0.8B | 9 | 1.3 GB |
| Qwen3-VL-2B-Instruct | 31 | 4.0 GB |
| MiniCPM-V-4.7-1B | 9 | 2.0 GB |
| MiniCPM5-1B | 26 | 1.5 GB |
| EmbeddingGemma2 | 25 | 158 MB |

`VLLM-D3-Lite` is experimental and was not measured for this table.

Deleting the directory forces recompilation on the x86 host; changing the
quantization produces a different prefix, so old files never shadow the new
ones.

## 5. Supported models

| Model | Status | Notes |
|---|---|---|
| Qwen2.5-0.5B-Instruct | supported | text generation |
| Qwen3-0.6B | supported | |
| Qwen3-1.7B | supported | |
| Qwen3-4B | supported | |
| Qwen3.5-0.8B | supported | |
| Qwen3.5-2B | supported | |
| Qwen3-VL-2B-Instruct | supported | NPU vision tower (mmproj) |
| MiniCPM5-1B | supported | |
| MiniCPM5-2B | supported | |
| MiniCPM-V-4.7-1B | supported | NPU vision tower (mmproj) |
| VLLM-D3-Lite | experimental | - |
| EmbeddingGemma2 | supported | context up to 4096 tokens |

## 6. Limitations

- The NPU path depends on the driver libraries from the board image; this
  package does not ship them.
- Model artifacts are generated on the x86 host; the board runtime does not
  compile them, and `libcompiler_adla.so` must not be loaded in a board runtime
  process.
- `VLLM-D3-Lite` is experimental: stable execution and correct output are not
  guaranteed.
- Multimodal input (mmproj) uses the NPU only for the Qwen3-VL-2B and
  MiniCPM-V-4.7 vision towers when their tower artifacts are present; other
  mmproj models fall back to the CPU tower. Tower artifacts must be generated
  ahead of time by the host compile flow (for example `llama-mtmd-cli` with the
  mmproj and `GGML_ADLA_COMPILE_ONLY=1`).

## 7. Performance and numerical results

See [README.md](../../README.md) for text and embedding performance and
numerical stability.
