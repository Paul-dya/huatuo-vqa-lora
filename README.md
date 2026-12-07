# HuatuoGPT-Vision-7B Medical VQA: V100S-32GB LoRA Fine-Tuning & Evaluation

基于 **HuatuoGPT-Vision-7B (Qwen2.5-VL 底座)** 的医学影像多模态问答（VQA-RAD）参数高效微调（LoRA）与离线超算部署项目。针对 **Tesla V100S-PCIE-32GB（Volta 架构，SM 7.0）** 硬件特性完成全流程兼容适配与定量评测闭环。

---

## 1. 核心实验结果（VQA-RAD 测试集 451 条）

| 评测维度 | Zero-shot 基线 (`baseline`) | LoRA 微调后 (`lora_r16`) | 变化与收益 |
|---|---:|---:|---|
| **封闭式问答准确率** (`closed_acc`, 251题) | **78.88%** (198/251) | **78.88%** (198/251) | **持平（无退化）** |
| **开放式问答 ROUGE-L** (`open_rougeL`, 200题) | **0.1052** | **0.4080** | **+0.3028（提升 3.88× / +287.8%）** |
| **全集整体 ROUGE-L** (`overall_rougeL`, 451题) | **0.4816** | **0.6199** | **+0.1383（+28.7%）** |
| **单图平均推理延迟** (`avg_latency_sec`) | **0.536 s/图** | **0.392 s/图** | **提速 26.9%** |
| **推理峰值显存** (`peak_vram_gb`) | **15.64 GB** | **15.67 GB** | **几乎零增量** |

### LoRA 训练配置与收敛表现
* **训练数据**：VQA-RAD 训练集 1,793 条样本（`r=16, lora_alpha=32`, `target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]`）
* **训练策略**：`epochs=3`, `grad_accum=8`, `lr=1e-4`（Cosine + 5% Warmup）, **Prompt 损失掩码**（`labels[:, :prompt_len] = -100`，仅监督助手回答）
* **硬件与显存**：单卡 Tesla V100S 32GB，训练总耗时 **5147.53 s（约 1 小时 26 分钟）**，训练峰值显存 **17.15 GB**
* **Loss 收敛**：`1.4415`（step 25）$\to$ `0.5133`（step 50）$\to$ `0.3104`（epoch 2）$\to$ **`0.1786`**（step 675）

### 典型病例对比（Case Study，ROUGE-L 0.00 $\to$ 1.00）

| 样本 | 问题 | 标准答案 (GT) | Zero-shot 基线输出 | LoRA 微调后输出 |
|---:|---|---|---|---|
| `#8` | `is the heart size in this image smaller or larger than if the image was taken ap?` | `smaller` | `Yes.`（受提示词诱导误答为 Yes/No） | **`smaller`** |
| `#28` | `what bright white structures form an x?` | `lateral ventricles` | `Yes.` | **`lateral ventricles`** |
| `#41` | `what is the dark structure underneath the skin?` | `fat` | `Yes. The dark structure underneath the skin appears to be a hematoma.`（产生幻觉） | **`fat`** |

---

## 2. V100S-32GB 硬件适配关键点

1. **混合精度方案（FP16 底座 + FP32 LoRA + GradScaler）**：Volta 架构硬件不支持 `bfloat16`，直接全 FP16 训练配合 `GradScaler` 会触发 `Attempting to unscale FP16 gradients`。本项目将冻结的 7B 底座以 `torch.float16` 加载节省显存，可训练 LoRA 参数保持 `float32`，前向采用 `torch.amp.autocast("cuda", dtype=torch.float16)` 并配合 `GradScaler` + `Gradient Checkpointing`（`use_reentrant=False`）。
2. **注意力实现**：V100 不支持 `FlashAttention-2`，统一切换为 PyTorch 原生 `attn_implementation="sdpa"`。
3. **离线计算节点适配**：针对无外网计算节点，设置 `HF_HUB_OFFLINE=1` 并显式传入 `use_kernels=False`，禁用 `transformers 5.x` 自动在线拉取 `liger-kernels`。
4. **动态分辨率边界**：`AutoProcessor` 限定 `min_pixels=256*28*28`、`max_pixels=512*28*28`，兼顾医学影像细节与单卡显存安全。

---

## 3. 目录结构

```text
huatuo-vqa-lora/
├── README.md
├── requirements.txt
├── .gitignore
├── scripts/
│   ├── infer_test.py              # V100 适配版单图推理验证
│   ├── eval_vqa.py                # VQA-RAD 评测脚本（封闭题 Acc + 开放题 ROUGE-L）
│   ├── train_lora.py              # LoRA 微调脚本（Prompt Loss Masking + FP16/FP32 混合精度）
│   ├── run_infer.sbatch           # Slurm 推理作业脚本
│   ├── run_eval_baseline.sbatch   # Slurm Zero-shot 基线评测脚本
│   ├── run_train_lora.sbatch      # Slurm LoRA 微调脚本
│   └── run_eval_lora.sbatch       # Slurm 微调后评测脚本
└── outputs/
    ├── baseline_metrics.json      # Zero-shot 基线评测结果
    ├── lora_r16_metrics.json      # LoRA 微调后评测结果
    └── lora_vqa_rad/
        └── train_history.json     # 训练 Loss 曲线与显存记录
```

---

## 4. 快速复现（Slurm 超算环境）

```bash
# 1. Zero-shot 基线评测
sbatch scripts/run_eval_baseline.sbatch

# 2. 提交 LoRA 微调并串联微调后自动评测
TRAIN_JOB=$(sbatch --parsable scripts/run_train_lora.sbatch)
sbatch --dependency=afterok:$TRAIN_JOB scripts/run_eval_lora.sbatch
```
