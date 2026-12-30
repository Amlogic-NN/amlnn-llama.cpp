# llama.cpp ADLA NPU 版本

**CN** | [EN](ADLA.md) | [README](../../README.md)

本包用于在 Amlogic ADLA NPU 上运行 llama.cpp，

**让 llama.cpp 与 Amlogic NPU 协同工作，简化端侧大模型部署。**

```mermaid
flowchart LR
    subgraph HOST["x86 主机：编译一次"]
        A["GGUF 模型 / mmproj<br/>Q4_0 / Q4_1 / Q8_0<br/>Q4_K 转为 Q4_1"] --> B["llama.cpp<br/>ADLA Backend"]
        B --> C["ADLA Compiler3<br/>+ plan 构建"]
        C --> D["产物缓存<br/>.adla + .plan"]
    end
    subgraph BOARD["Aarch64 板端：运行"]
        D --> E["llama.cpp<br/>ADLA Backend"]
        E --> F["ADLA Runtime<br/>NNSDK"]
        F --> G["Amlogic NPU"]
    end
    classDef model fill:#eff6ff,stroke:#8bb9ec,color:#143a63,stroke-width:1px
    classDef core fill:#1769b2,stroke:#1769b2,color:#ffffff,stroke-width:1px
    classDef output fill:#f4f9ff,stroke:#8bb9ec,color:#143a63,stroke-width:1px
    class A model
    class B,E core
    class C,D,F,G output
```

- **原生融入 llama.cpp**：通过 ADLA Backend 对接 llama.cpp，沿用熟悉的 GGUF 模型和工具链。
- **释放端侧 NPU 算力**：将支持的模型计算交由 Amlogic ADLA NPU 加速，服务端侧 LLM、Embedding 与视觉应用。
- **简单的模型部署**：在 x86 主机上编译一次模型计算图，把生成的 `.adla` / `.plan` 缓存拷到板端复用；板端包只包含运行时，直接执行缓存产物。
- **灵活的应用接入**：支持命令行和服务模式，覆盖对话、文本生成、Embedding 与视觉（mmproj）场景。

### 架构

```mermaid
flowchart LR
    subgraph HOST["x86 主机：编译"]
        M["GGUF 模型 / mmproj"] --> H["llama.cpp / GGML"]
        H --> HB["ADLA Backend<br/>host 构建"]
        HB --> HM["libggml-adla-models.so<br/>+ libcompiler_adla.so"]
        HM --> ART["产物缓存<br/>.adla + .plan<br/>GGML_ADLA_OUTPUT_DIR"]
    end
    subgraph BOARD["Aarch64 板端：运行"]
        A["llama-cli / llama-server<br/>llama-embedding / llama-mtmd-cli"] --> B["llama.cpp / GGML"]
        ART --> B
        B --> C["ADLA Backend<br/>glue + graph runtime"]
        C --> R["ADLA Runtime<br/>预编译 libggml-adla-internal.a"]
        R --> N["NNSDK<br/>libnnsdk.so"]
        N --> P["Amlogic NPU"]
        C --> CPU["CPU 回退"]
        C --> VK["内嵌 Vulkan<br/>attention sink（可选）"]
    end
    classDef model fill:#eff6ff,stroke:#8bb9ec,color:#143a63,stroke-width:1px
    classDef core fill:#1769b2,stroke:#1769b2,color:#ffffff,stroke-width:1px
    classDef output fill:#f4f9ff,stroke:#8bb9ec,color:#143a63,stroke-width:1px
    class A,M model
    class H,HB,B,C,R,N,P core
    class HM,ART,CPU,VK output
```

x86 主机构建包含编译器和 plan 构建器。Aarch64 板端构建只包含运行时：它加载
x86 上预生成的产物，本身不编译模型。

### 环境要求
- 芯片：A311Y3
- NNSDK：v1.3.0
- 模型：GGUF 格式，量化权重支持 Q4_0、Q4_1、Q8_0；Q4_K 会转换为 Q4_1
- 磁盘空间：在 x86 主机上编译时每个模型需要约 1–4 GB 临时空间
- 系统：Armbian (Debian)

## 2. 从代码构建 ggml-adla

本章节说明如何从本仓源码构建 ggml-adla，以及在主机/板端编译和运行模型。英文完整
文档见 [README.md](../../README.md)；英文构建指南见 [ADLA.md](ADLA.md)。

### 2.1 源码结构

公开仓库从源码构建 ADLA backend glue、公共 graph/runtime 和 llama.cpp 工具；模型/plan
编译器和依赖 NNSDK 的运行时以预编译库形式提供，放在单独的发布包中，**不在 Git 中**。

从 release 页面下载 `amlnn-prebuilt-v0.7.0-aml.tar.gz` 并解压。可以把生成的
`prebuilt/` 目录放到 `ggml/src/ggml-adla/prebuilt`（自动识别），也可以放在其他位置
并通过 `-DGGML_ADLA_PREBUILT_DIR=/path/to/prebuilt` 指定。

| 路径 | 内容 |
|---|---|
| `ggml/src/ggml-adla/` | backend glue、graph/runtime、FlatBuffers schema 与构建文件 |
| `prebuilt/x86_64/libggml-adla-models.so` | 主机编译器/plan 库及 runtime 符号（预编译发布包） |
| `prebuilt/x86_64/libcompiler_adla.so` | ADLA Compiler3 库（预编译发布包） |
| `prebuilt/aarch64/libggml-adla-internal.a` | Linux AArch64 板端运行时归档（预编译发布包） |
| `prebuilt/android64/libggml-adla-internal.a` | Android arm64 板端运行时归档（预编译发布包） |
| `tools/mtmd/adla_vision.{h,cpp}` | NPU vision tower 桥接 |

x86 主机构建链接预编译的编译器/模型库，可编译模型；AArch64 板端构建只链接预编译
运行时归档，执行预生成产物；Android arm64 构建链接 Android 归档，CMake 按目标平台
自动选择。板端运行时进程不得加载 `libcompiler_adla.so`。

### 2.2 构建准备

- 目标硬件：A311Y3 开发板，系统 Armbian (Debian)；编译和交叉编译使用 x86_64 Linux 主机。
- CMake 3.14 或更高版本、C/C++17 编译器和 Make/Ninja。
- 模型格式：GGUF，量化权重支持 Q4_0、Q4_1、Q8_0；Q4_K 会转换为 Q4_1。
- 磁盘空间：在 x86 主机编译时每个模型需要约 1–4 GB 临时空间。
- ADLA 预编译发布包：release 页面的 `amlnn-prebuilt-v0.7.0-aml.tar.gz`，包含 x86_64 主机库、
  Linux AArch64 与 Android arm64 运行时归档。
- NNSDK v1.3.0：构建需要 `nnsdk2.h`；运行时库（`libnnsdk.so`、`libadla.so`）由板端镜像提供。
- Vulkan SDK 组件：headers、loader 库、`glslc` 和 SPIRV-Headers。即使
  `-DGGML_VULKAN=OFF` 也需要，因为 ADLA backend 内部包含 Vulkan attention sink。
- 交叉编译：AArch64 工具链、目标 Vulkan headers 和 loader（或 stub），以及主机 `glslc`。
- x86 主机编译不需要 NPU。

### 2.3 x86_64 主机构建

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

主机构建会自动使用 `${GGML_ADLA_PREBUILT_DIR}/x86_64/libggml-adla-models.so` 和
`libcompiler_adla.so`。若把发布包解压到 `ggml/src/ggml-adla/prebuilt`，
`GGML_ADLA_PREBUILT_DIR` 会被自动识别。若 CMake 仍未找到，可传
`-DGGML_ADLA_MODELS_PREBUILT=...` 或 `-DGGML_ADLA_COMPILER_LIB=...`。如果 CMake 能从
标准环境找到 Vulkan SDK，可省略 Vulkan 相关变量。

运行主机工具时：

```sh
export LD_LIBRARY_PATH=$PWD/build-x86/bin:/path/to/prebuilt/x86_64:$LD_LIBRARY_PATH
```

### 2.4 AArch64 板端构建

在板端直接构建：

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

板端构建会自动选择 `${GGML_ADLA_PREBUILT_DIR}/aarch64/libggml-adla-internal.a`。
`GGML_ADLA_NNSDK_LIB` 可选，用于把运行时库路径写入 loader。板端不要设置
`GGML_ADLA_MODELS_PREBUILT`。

### 2.5 交叉编译（x86_64 -> AArch64）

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

`Vulkan_LIBRARY` 必须是 AArch64 库或 stub；`glslc` 使用主机版本。构建会自动使用主机
工具链运行 shader 生成器。

### 2.6 Android arm64 构建

预编译发布包包含 `android64/libggml-adla-internal.a`。当 `CMAKE_SYSTEM_NAME` 为
`Android` 时，CMake 会自动选择它。以下示例使用 NDK r30：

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

说明：

- NDK 不包含 `vulkan/vulkan.hpp`；`Vulkan_INCLUDE_DIR` 要指向主机 Vulkan SDK 的 include。
  `vulkan/vulkan.h` 与 `libvulkan.so` 由 NDK sysroot 提供。
- shared 构建需要 `ANDROID_ALLOW_UNDEFINED_SYMBOLS=ON`，因为
  `ggml_backend_init_by_type` 在运行时由 `libggml.so` 解析。
- 目标 Android 镜像必须提供 NNSDK 运行时（`libnnsdk.so`、`libadla.so`）；Android 构建不要
  设置 `GGML_ADLA_MODELS_PREBUILT`，CMake 会拒绝。
- OpenMP 会链接 NDK 的 `libomp.so`；需要随应用打包，或传入 `-DGGML_OPENMP=OFF`。

### 2.7 CMake 选项

| 选项 | 默认值 | 作用 |
|---|---|---|
| `GGML_ADLA` | `OFF` | 启用 ADLA backend |
| `GGML_ADLA_PREBUILT_DIR` | 若存在 `ggml/src/ggml-adla/prebuilt` 则用它，否则用 `$GGML_ADLA_PREBUILT_DIR` | 解压后的预编译发布包根目录 |
| `GGML_ADLA_NNSDK_INCLUDE_DIR` | 自动查找 | 包含 `nnsdk2.h` 的目录 |
| `GGML_ADLA_NNSDK_LIB` | 空 | 可选的板端 `libnnsdk.so` 路径 |
| `GGML_ADLA_MODELS_PREBUILT` | 主机默认 `${GGML_ADLA_PREBUILT_DIR}/x86_64/libggml-adla-models.so` | 主机编译器/模型库 |
| `GGML_ADLA_COMPILER_LIB` | 自动查找 `${GGML_ADLA_PREBUILT_DIR}/x86_64/libcompiler_adla.so` | 主机 Compiler3 库 |
| `GGML_ADLA_INTERNAL_ARCHIVE` | 目标平台默认 `${GGML_ADLA_PREBUILT_DIR}/aarch64` 或 `android64` 归档 | 板端/Android 运行时归档 |
| `GGML_ADLA_SCHEMA_GEN` | `OFF` | 用 `flatc` 重新生成 FlatBuffers headers（仅开发用） |
| `GGML_VULKAN` | `OFF` | 保持关闭；内嵌 Vulkan sink 始终构建 |
| `GGML_NATIVE` | 原生构建为 ON | 交叉编译设为 `OFF` |

仅重建 backend 库可用 `cmake --build build-x86 --target ggml-adla`。

## 3. 使用方法

### 3.1 快速开始
[下载预编译文件](https://github.com/Amlogic-NN/amlnn-llama.cpp/releases/tag/v0.7.0-aml) 

```sh
cd aarch64
export LD_LIBRARY_PATH=$(pwd):$LD_LIBRARY_PATH
export GGML_ADLA_OUTPUT_DIR=$PWD/adla_output

# 文本生成
./llama-cli -m /path/Qwen3-0.6B-Q8_0.gguf -ngl 99 -ub 256 -p "你好" -n 64

# OpenAI 兼容服务
./llama-server -m /path/Qwen3-0.6B-Q8_0.gguf -ngl 99 -ub 256 --port 8080

# 取 embedding
./llama-embedding -m /path/embeddinggemma-2-Q8_0.gguf -ngl 99 \
    -p "some text" -b 512 -c 512 --embd-normalize -1
```

板端包只包含运行时。请按 2.3 节从源码构建主机工具（或使用预编译主机工具），
在 x86 主机上用 compile-only 模式生成模型产物（见 3.5 节），把产物目录拷到板端，
并让 `GGML_ADLA_OUTPUT_DIR` 指向该目录。板端直接加载其中的 `.adla` 与 `.plan`。

使用与 plan 匹配的 micro-batch：Qwen2.5、Qwen3 与 Qwen3-VL 的 plan 使用
`-ub 256`；MiniCPM-V 4.7 使用 `-ub 64`，其图片输入在 512x512 下会展开为 202 个
token，需加 `--image-max-tokens 48`（或重新编译更大 batch 的 plan）。

### 3.2 入口程序

| 程序 | 用途 |
|---|---|
| `llama-cli` | 交互式或单次生成 |
| `llama-server` | HTTP 接口（`/v1/chat/completions`、`/v1/completions`、`/v1/embeddings`） |
| `llama-embedding` | 直接输出 embedding 向量 |
| `llama-simple` | 最小示例，用来确认环境是否可用 |
| `llama-mtmd-cli` | 多模态（图片 + 文本）推理，以及 vision tower 编译 |

`-ngl 99` 表示把模型放到 NPU 上。**不要加 `-dev ADLA`**：把设备列表限定成单个加速器会把 CPU
回退从调度器里去掉，后端不执行的算子就会读到上一轮的数据，输出退化成乱码，解码速度也会变慢。



### 3.3 环境变量

| 变量 | 含义 |
|---|---|
| `GGML_ADLA_OUTPUT_DIR` | 产物缓存目录，默认 `./adla_output/` |
| `GGML_ADLA_MODEL_NAME` | 覆盖缓存文件名前缀（默认取 GGUF 的 `general.name` 加量化） |
| `GGML_ADLA_COMPILE_ONLY` | x86 主机 compile-only 模式：只生成产物/plan，不在 NPU 上执行 |
| `GGML_ADLA_VTOWER` | 存在 mmproj vision tower 产物时在 NPU 上运行；`0` 禁用并使用 CPU tower |
| `GGML_ADLA_VTOWER_BUCKETS` | Qwen3-VL vision tower 编译期 patch ladder，例如 `1024,2304`；默认 `1024,2304,4096` |

### 3.4 产物缓存规则

产物名为 `<模型名>_<量化>_<图键>_....adla`，其中模型名和量化来自 GGUF
（`general.name`、`general.file_type`）。每个模型一组文件（本次发布实测；
文件数为 `.adla` 数量，目录内另有一个 `.plan`；Qwen3.5-0.8B、Qwen3-VL-2B、
MiniCPM-V-4.7 包含 tower 产物）：

| 模型 | 文件数 | 体积 |
|---|---|---|
| Qwen2.5-0.5B-Instruct | 26 | 725 MB |
| Qwen3-0.6B | 30 | 852 MB |
| Qwen3.5-0.8B | 9 | 1.3 GB |
| Qwen3-VL-2B-Instruct | 31 | 4.0 GB |
| MiniCPM-V-4.7-1B | 9 | 2.0 GB |
| MiniCPM5-1B | 26 | 1.5 GB |
| EmbeddingGemma2 | 25 | 158 MB |

`VLLM-D3-Lite` 为实验性支持，本次未纳入上表测量。

删除目录后需在 x86 主机重新生成；换量化会得到不同前缀，不会误用旧文件。

### 3.5 在 x86 主机上生成产物

产物在 x86 主机生成；板端运行时不做编译。生成完把目录拷到板端，用
`GGML_ADLA_OUTPUT_DIR` 指过去即可（不需要 NPU）。

文本模型（会写出 `.adla` 与 `.plan`）：

```sh
export GGML_ADLA_OUTPUT_DIR=/path/to/art
GGML_ADLA_COMPILE_ONLY=1 ./llama-cli -m /path/Qwen3-0.6B-Q8_0.gguf \
    -p hi -n 1 -ngl 99 --no-warmup
```

视觉模型：先按上面生成文本产物，再把 mmproj vision tower 编译进同一目录：

```sh
GGML_ADLA_COMPILE_ONLY=1 GGML_ADLA_OUTPUT_DIR=/path/to/art \
    ./llama-mtmd-cli -m /path/Qwen3VL-2B-Instruct-Q8_0.gguf \
    --mmproj /path/mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf \
    -p hi -n 1 -ngl 99 --no-warmup
```

compile-only 的 tower 运行写出产物后立即退出，不加载文本模型、不编译文本产物；
文本产物与 plan 由上面的 `llama-cli` 生成。

完整构建步骤、板端/交叉编译和 CMake 选项见 2.3 节与 [ADLA.md](ADLA.md)。

## 4. 性能

以下数据在 a9 开发板（16 GiB 内存）上测得，产物已生成，温度 0。

### 4.1 文本生成

prefill 指提示词处理速度，decode 指生成阶段速度（单位都是 token/s）。
测量条件：512 token 提示词，生成 32 token。

| 模型 | 量化 | prefill (tok/s) | decode (tok/s) |
|---|---|---|---|
| Qwen3-0.6B | Q8_0 | 62 | 15 |
| Qwen3.5-0.8B | Q8_0 | 172 | 14 |
| MiniCPM5-1B | Q8_0 | 78 | 14 |


prefill 随提示词长度线性增长；decode 在上下文落在注意力窗口内时基本恒定，
超出后需要跨窗口搬运 KV，速度会下降。

### 4.2 Embedding

单条输入端到端耗时（含分词和池化）：

| 输入 token 数 | 耗时 |
|---|---|
| 128 | 0.16 s |
| 512 | 0.64 s |
| 1024 | 3.5 s |
| 2048 | 7.8 s |
| 4096 | 16.7 s |

**说明**：以上时间为llama-server 第2次以后的请求测得（模型已经加载并预热），第一次请求会包含模型加载时间。

用 `llama-server` 提供 embedding 服务时，`-ub` 要不小于你预期的最长输入（例如 `-ub 4096`）。
默认微批较小，请求过长会报 "input is too large ... increase the physical batch size"。

## 5. 数值稳定性

### 5.1 为什么与 CPU 结果不完全一致

ADLA NPU 执行的指令序列和 CPU 不同：权重重排、层间激活以较低精度保存、大矩阵乘的
累加顺序也不同。因此在该平台上无法与 CPU 参考做到逐位相同。差异只落在低位上，
所以下面的指标看的是**结果是否一致**（token 是否相同、embedding 的余弦相似度），
而不是逐位比较。

### 5.2 文本生成

贪心解码只看"token 是否相同"，不足以说明采样器在候选分数接近时会怎么选。
下面这组指标描述的是采样器每一步看到的 token 分布，对比对象是同一模型、同一提示词
在主机的 CPU 运行结果。

| 指标 | 含义 |
|---|---|
| top-1 | 概率最高的 token 是否相同 |
| 饱和 | top-1 概率 >= 0.9，此时 top-p 只能选中它，该步与后端无关 |
| TVD | 两个 softmax 分布的全变差距离；任何单个 token 被选中的概率差都不会超过这个值 |
| 核集 | top-p (0.9) 候选集合的 Jaccard 重合度 |
| 同抽一致率 | Σ p_i·q_i，两个后端各采样一次抽到同一 token 的概率 |

测量条件：512 token 提示词，温度 0；参考对象是同一 llama.cpp 版本的纯 CPU 构建
（不含 NPU，且与后端不共享代码路径）。

| 模型 | 步数 | top-1 | 饱和步数 | TVD 中位数 | TVD 最大值 | 核集重合 | 同抽一致率 |
|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | 13 | 13/13 | 12/13 | 0.0029 | 0.172 | 0.96 | 0.98 |
| Qwen3.5-0.8B | 14 | 14/14 | 13/14 | 0.0025 | 0.117 | 0.96 | 0.99 |
| MiniCPM5-1B | 13 | 13/13 | 12/13 | 0.0023 | 0.126 | 0.96 | 0.98 |


怎么读这张表：

- 12-13 个步被 top-1 饱和，这些步的采样不可能分叉。
- 其余步的 TVD 中位数约 0.3%：token 顺序不变，只是概率有轻微偏移。
- TVD 最大值（0.12-0.17）出现在 prefill 之后的头几步，那里前几名候选分数接近，
  但采样到的 token 仍然相同。


已验证范围是 512 token prefill、数十个解码步。更长上下文可以运行，但没有纳入本次测量，
请视为"数值接近"而非"逐 token 相同"。上下文建议不超过模型声明值或 8k 的 80%，
超出后精度会明显下降。

### 5.3 EmbeddingGemma2

与主机 CPU（llama.cpp v0.7.0）同模型的对比，双方 embedding 均做 L2 归一化：

| 输入 token 数 | 余弦相似度 | 最大绝对误差 | 平均绝对误差 |
|---|---|---|---|
| 128 | 0.99957646 | 8.51e-03 | 7.72e-04 |
| 256 | 0.99948436 | 9.05e-03 | 8.30e-04 |
| 512 | 0.99932283 | 7.54e-03 | 1.00e-03 |
| 1024 | 0.99927455 | 8.79e-03 | 1.03e-03 |
| 2048 | 0.99885305 | 1.07e-02 | 1.31e-03 |
| 4096 | 0.99824468 | 1.36e-02 | 1.61e-03 |

整个测试范围内余弦都在 0.998 以上。向量与 CPU 不逐位相同，检索类应用请用相似度
阈值（0.99 以上）判断，不要做精确比较。

## 6. 支持的模型

| 模型 | 支持情况 | 备注 |
|---|---|---|
| Qwen2.5-0.5B-Instruct | 支持 | 文本生成 |
| Qwen3-0.6B | 支持 | |
| Qwen3-1.7B | 支持 | |
| Qwen3-4B | 支持 | |
| Qwen3.5-0.8B | 支持 | |
| Qwen3.5-2B | 支持 | |
| Qwen3-VL-2B-Instruct | 支持 | NPU vision tower（mmproj） |
| MiniCPM5-1B | 支持 | |
| MiniCPM5-2B | 支持 | |
| MiniCPM-V-4.7-1B | 支持 | NPU vision tower（mmproj） |
| VLLM-D3-Lite | 实验性 | - |
| EmbeddingGemma2 | 支持 | 上下文最长 4096 token |

## 7. 已知限制

- NPU 路径依赖板端镜像提供的驱动库，本包不包含。
- 模型产物在 x86 主机生成；板端运行时不做编译，且板端运行时进程不得加载 `libcompiler_adla.so`。
- `VLLM-D3-Lite` 为实验性支持，不保证运行稳定和输出正确。
- 多模态输入（mmproj）仅在 Qwen3-VL-2B 与 MiniCPM-V-4.7 的 vision tower
  产物齐全时走 NPU，其他 mmproj 模型回退到 CPU tower。Tower 产物需提前通过
  host 编译流程生成（例如使用 `llama-mtmd-cli`、指定 mmproj 并设置
  `GGML_ADLA_COMPILE_ONLY=1`）。
