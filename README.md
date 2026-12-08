# HuatuoGPT-Vision-7B Medical VQA: Legacy GPU (V100 / T4 / P100) LoRA Toolkit

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Hardware: V100 / T4 / P100](https://img.shields.io/badge/GPU-V100%20%7C%20T4%20%7C%20P100-green.svg)](#2-why-this-repo-legacy-gpu-pitfalls-solved--vram-budget)
[![Base: Qwen2.5-VL](https://img.shields.io/badge/Model-HuatuoGPT--Vision--7B--Qwen2.5VL-orange.svg)](#)

**English** | **[中文说明](#中文说明)**

A production-ready, **offline-compatible LoRA fine-tuning, evaluation, DICOM preprocessing, and side-by-side Gradio demo toolkit** for **HuatuoGPT-Vision-7B (Qwen2.5-VL)** tailored for **Volta / Turing / Pascal GPUs (Tesla V100 32GB, T4, P100)**—eliminating `bfloat16`, `FlashAttention-2`, `GradScaler`, and offline `liger-kernels` failures out of the box.

![Training Loss and VQA-RAD Evaluation Comparison](assets/training_and_eval.svg)

---

## 1. Key Results on VQA-RAD (451 Test Samples, Single V100S-32GB)

| Metric | Zero-shot Base | LoRA Fine-tuned (`r=16`) | Delta |
|---|---:|---:|---|
| **Closed-ended Accuracy** (251 Qs) | **78.88%** (198/251) | **78.88%** (198/251) | **0.00%** (No forgetting) |
| **Open-ended ROUGE-L** (200 Qs) | **0.1052** | **0.4080** | **+0.3028 (3.88× / +287.8%)** |
| **Overall ROUGE-L** (451 Qs) | **0.4816** | **0.6199** | **+0.1383 (+28.7%)** |
| **Avg Latency** (s / image) | **0.536 s** | **0.392 s** | **26.9% faster** |
| **Peak Inference VRAM** | **15.64 GB** | **15.67 GB** | **+0.03 GB** |

* **LoRA Training Cost (1,793 samples, 3 epochs, `grad_accum=8`)**: **5,147.53 s (~1h 26m)** on a single V100S-32GB, **Peak VRAM: 17.15 GB**, Loss converged smoothly from **`1.4415` $\to$ `0.1786`**.

### Real Case Studies (ROUGE-L: `0.00` $\to$ `1.00`)

| Sample | Question | Ground Truth | Zero-shot Base | LoRA Fine-tuned (`r=16`) |
|---:|---|---|---|---|
| `#8` | `is the heart size in this image smaller or larger than if the image was taken ap?` | `smaller` | `Yes.` | **`smaller`** |
| `#28` | `what bright white structures form an x?` | `lateral ventricles` | `Yes.` | **`lateral ventricles`** |
| `#41` | `what is the dark structure underneath the skin?` | `fat` | `Yes. The dark structure underneath the skin appears to be a hematoma.` *(hallucination)* | **`fat`** |

---

## 2. Why This Repo? Legacy GPU Pitfalls Solved & VRAM Budget

Official Qwen2.5-VL / MLLM scripts assume Ampere+ GPUs (A100/H100) and live internet access, causing immediate crashes on V100/T4/P100 or air-gapped HPC compute nodes:

| Failure Mode on V100 / Offline HPC | Root Cause | Solution in This Toolkit |
|---|---|---|
| `bfloat16` crash / slow emulation | Volta (SM 7.0) lacks hardware BF16 | Frozen 7B base in `torch.float16` |
| `Attempting to unscale FP16 gradients` | `GradScaler` requires FP32 trainable weights | Keep LoRA weights in `FP32` + `autocast(fp16)` + `GradScaler` |
| `flash_attn` build/runtime failure | FlashAttention-2 requires Ampere+ (SM 8.0+) | Native PyTorch `attn_implementation="sdpa"` |
| `liger-kernels` Hub download error | `transformers 5.x` fetches kernels online | `use_kernels=False` + `HF_HUB_OFFLINE=1` |
| Raw 16-bit DICOM contrast loss | Clinical `.dcm` needs HU windowing | `scripts/dicom_preprocess.py` (lung/mediastinum/brain/bone presets) |

**VRAM Budget on V100S-32GB**:
* **Full SFT (AdamW)**: ~14 GB weights + ~14 GB grads + ~84 GB FP32 optimizer states = **>110 GB** (OOM)
* **This Repo (FP16 Base + FP32 LoRA `r=16` + Gradient Checkpointing + `max_pixels=512*28*28`)**: **17.15 GB** training / **15.67 GB** inference.

---

## 3. Quickstart

### A. DICOM (`.dcm`) Preprocessing with Clinical Windowing
```bash
# Single file with lung window (WL=-600, WW=1500)
python scripts/dicom_preprocess.py --input sample.dcm --output sample.png --preset lung

# Batch convert a folder using DICOM header WindowCenter/WindowWidth
python scripts/dicom_preprocess.py --input ./dicoms --output ./pngs --preset auto
```

### B. Side-by-Side Gradio Comparison UI (~16 GB VRAM)
Uses `PeftModel` adapter toggling (`model.disable_adapter()`) so both Zero-shot and LoRA run on a **single GPU**:
```bash
python scripts/app_gradio.py
```

### C. Evaluation & LoRA Training (Slurm HPC)
```bash
# 1. Zero-shot baseline evaluation (451 VQA-RAD test samples)
sbatch scripts/run_eval_baseline.sbatch

# 2. LoRA fine-tuning + chained post-training evaluation
TRAIN_JOB=$(sbatch --parsable scripts/run_train_lora.sbatch)
sbatch --dependency=afterok:$TRAIN_JOB scripts/run_eval_lora.sbatch
```

### D. Multimodal Medical RAG Web App (FastAPI + Guideline Citations)
Closed-loop pipeline: **Image/DICOM Upload $\to$ HuatuoGPT-Vision-7B + LoRA (or OpenAI-compatible Vision API) $\to$ Clinical Guideline Retrieval $\to$ Cited Auxiliary Report**:
```bash
# Local GPU mode (uses HuatuoGPT-Vision-7B + LoRA on V100/T4)
uvicorn rag.server:app --host 0.0.0.0 --port 8000

# Or OpenAI-compatible Vision API mode (e.g., vLLM / cloud gateway)
VISION_BACKEND=openai OPENAI_BASE=http://127.0.0.1:8001/v1 OPENAI_API_KEY=your_key \
  uvicorn rag.server:app --host 0.0.0.0 --port 8000
```
Open `http://localhost:8000` in your browser to upload `.png/.jpg/.dcm` files, pick a clinical window preset, and inspect retrieved guideline citations.

---

<a id="中文说明"></a>
## 中文说明

本项目针对 **Tesla V100 / T4 / P100 等老旧算力卡** 与 **无外网超算计算节点**，提供一套开箱即用的 **HuatuoGPT-Vision-7B (Qwen2.5-VL)** 医学多模态问答微调、评测、**DICOM 窗宽窗位预处理**与 **Gradio 双模型对比演示**脚手架。

### 核心解决的 5 个工程痛点
1. **Volta 架构混合精度**：冻结 7B 底座用 `FP16` 省显存，仅占 <0.3% 的 LoRA 旁路参数保持 `FP32`，配合 `autocast(fp16) + GradScaler + Gradient Checkpointing`，训练峰值显存仅 **17.15 GB**。
2. **注意力与离线兼容**：禁用 `flash_attention_2` 改用原生 `sdpa`，并通过 `use_kernels=False` 解决 `transformers 5.x` 在离线节点拉取 `liger-kernels` 报错的问题。
3. **Prompt 损失掩码（Loss Masking）**：`train_lora.py` 自动将用户提问前缀的 `labels` 置为 `-100`，仅对助手回答计算交叉熵损失，消除 Zero-shot 回答冗长的问题，使开放式问答 ROUGE-L 从 **`0.1052` 飙升至 `0.4080`（+287.8%）**，推理延迟降低 **26.9%**，同时封闭题准确率稳固保持 **`78.88%`**。
4. **DICOM 医学影像预处理**：[scripts/dicom_preprocess.py](scripts/dicom_preprocess.py) 支持自动读取 `RescaleSlope/Intercept` 转 HU 值，并提供肺窗（`lung`）、纵隔窗（`mediastinum`）、脑窗（`brain`）、骨窗（`bone`）一键转换。
5. **单卡对比演示界面**：[scripts/app_gradio.py](scripts/app_gradio.py) 利用 `model.disable_adapter()` 在单卡 ~16GB 显存内实现 Zero-shot 与 LoRA 同屏对比。

---

## Directory Structure

```text
huatuo-vqa-lora/
├── README.md
├── LICENSE
├── requirements.txt
├── assets/
│   └── training_and_eval.svg      # Loss curve & VQA-RAD before/after chart
├── scripts/
│   ├── dicom_preprocess.py        # DICOM (.dcm) HU windowing -> RGB PNG
│   ├── app_gradio.py              # Single-GPU side-by-side Gradio demo
│   ├── infer_test.py              # Single-image V100 inference check
│   ├── eval_vqa.py                # VQA-RAD evaluation (Closed Acc + Open ROUGE-L)
│   ├── train_lora.py              # LoRA SFT (Prompt masking + FP16/FP32 GradScaler)
│   └── run_*.sbatch               # Slurm job scripts
└── outputs/
    ├── baseline_metrics.json
    ├── lora_r16_metrics.json
    └── lora_vqa_rad/train_history.json
```
