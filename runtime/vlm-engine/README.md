# 本地多模态推理引擎运行时目录（`runtime/vlm-engine/`）

本目录用于可选内置轻量级 **`llama.cpp`（`llama-server`）** 独立子进程推理引擎（MIT 协议，仅约 15–30 MB，不包含模型权重）：

- **Windows（推荐 Vulkan / CPU 通用版）**：将官方发布的 `llama-server.exe` 及同目录依赖 `.dll`（`llama.dll`、`ggml*.dll`、`mtmd.dll` 等）直接放入本目录（或 `runtime/vlm-engine/win64/`）。
- **macOS（Apple Silicon Metal）**：将 `llama-server` 及依赖 `.dylib` 放入本目录（或 `runtime/vlm-engine/macos/`）；若本机已通过 Homebrew 安装 `llama.cpp`（`/opt/homebrew/bin/llama-server`），软件也会自动检测使用。

查找优先级：
1. 环境变量 `FDM_LLAMA_SERVER_BIN`
2. 项目内置目录 `runtime/vlm-engine/`（及 `win64/`、`macos/`、`bin/` 子目录）
3. 用户配置的智能模型目录 `<ai_models_dir>/vlm-engine/`
4. 系统 `PATH` 及常见安装路径（如 `/opt/homebrew/bin/llama-server`）

> 模型权重（如 `Qwen3-VL-2B-Instruct` 的 `.gguf` 与 `mmproj*.gguf`）仍统一存放于 `runtime/ai-models/local-vlm/`，由软件在 **`工具 → 本地多模态智能副驾驶…`** 中一键拉起并在退出时自动回收内存。
