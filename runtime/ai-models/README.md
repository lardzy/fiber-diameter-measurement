# 智能测量默认模型目录（`runtime/ai-models/`）

本目录是软件默认的**项目内统一模型放置位置**（可在 **`工具 → 首选项 → 图像与智能分析 → 智能测量模型目录`** 中改为任意自定义目录）。  
所有模型权重均由 `.gitignore` 自动忽略，不会提交进 Git 仓库；用户只需将对应模型文件直接复制/粘贴到下方子目录即可自动生效：

```text
runtime/ai-models/
├── vision-models/          # Phase 2A/2B 轻量视觉特征 ONNX 模型（直接粘贴 .onnx 即可自动加载）
│   ├── dinov2_vits14_reg4_dense518.onnx     # 通用粘连截面单次前向密集特征（约 84 MB，CPU ~102 ms）
│   └── mobilenetv4_conv_small_224.onnx      # 测径候选轻量化预分类编码器（约 9.5 MB，CPU ~32 ms）
├── offline-engines/        # Phase 3A 离线分割引擎包（直接粘贴含 engine.json 的子目录即可自动发现）
│   └── micro_sam_vit_t_lm/ # μSAM ViT-T LM 纯 CPU ONNX 离线引擎包（约 29 MB）
└── local-vlm/              # Phase 3B 本地轻量 2B–4B 多模态模型权重（GGUF + mmproj）
    └── qwen3_vl_2b/        # 实测最优轻量 VLM：Qwen3-VL-2B-Instruct（约 1.48 GB）
```

> 提示：即使不放入任何额外模型，软件的 Phase 1/2A/2B/3B 核心功能仍可基于内置离线物理/几何/规则引擎完整运行。
