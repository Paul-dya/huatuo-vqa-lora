"""Multimodal Medical RAG FastAPI Server: Image/DICOM -> HuatuoGPT-Vision -> Guideline RAG -> Report."""

import base64
import io
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional

import requests
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from dicom_preprocess import WINDOW_PRESETS, dicom_to_pil  # noqa: E402
from retriever import GuidelineRetriever  # noqa: E402

GUIDELINES_DIR = Path(__file__).resolve().parent / "guidelines"
FRONTEND_DIR = Path(__file__).resolve().parent / "frontend"

# Vision backend: "local" (HuatuoGPT-Vision-7B + LoRA), "openai" (OpenAI-compatible /chat/completions), or "demo"
VISION_BACKEND = os.environ.get("VISION_BACKEND", "local")
MODEL_PATH = os.environ.get(
    "HUATUO_MODEL_PATH",
    os.path.expanduser("~/huatuo-intern/models/HuatuoGPT-Vision-7B-Qwen2.5VL"),
)
LORA_PATH = os.environ.get(
    "HUATUO_LORA_PATH",
    os.path.expanduser("~/huatuo-intern/outputs/lora_vqa_rad"),
)

# Optional OpenAI-compatible API (works for vLLM, CSU gateway, DeepSeek, etc.)
OPENAI_BASE = os.environ.get("OPENAI_BASE", "http://127.0.0.1:8001/v1").rstrip("/")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
OPENAI_VISION_MODEL = os.environ.get("OPENAI_VISION_MODEL", "HuatuoGPT-Vision-7B")
OPENAI_TEXT_MODEL = os.environ.get("OPENAI_TEXT_MODEL", OPENAI_VISION_MODEL)

app = FastAPI(title="Multimodal Medical RAG (HuatuoGPT-Vision-7B + Clinical Guidelines)")
retriever = GuidelineRetriever(GUIDELINES_DIR)

_local_model = None
_local_processor = None


def _load_local_vision():
    global _local_model, _local_processor
    if _local_model is not None:
        return _local_model, _local_processor

    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    os.environ["HF_HUB_OFFLINE"] = "1"
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.float16,
        attn_implementation="sdpa",
        use_kernels=False,
        device_map="auto",
    )
    if LORA_PATH and os.path.isdir(LORA_PATH):
        model = PeftModel.from_pretrained(model, LORA_PATH)
    model.eval()
    processor = AutoProcessor.from_pretrained(
        MODEL_PATH, min_pixels=256 * 28 * 28, max_pixels=512 * 28 * 28
    )
    _local_model, _local_processor = model, processor
    return model, processor


def _pil_to_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _run_vision(img: Image.Image, question: str) -> str:
    prompt = (
        "Analyze this medical image carefully. Describe the key anatomical structures, "
        "abnormal imaging findings (location, density/signal, size/margins), and answer the user question.\n"
        f"Question: {question}"
    )
    if VISION_BACKEND == "demo":
        return (
            f"[Demo Mode] Visual analysis for '{question}': "
            "Hyperintense signal / focal lesion noted; recommend correlating with clinical guidelines."
        )

    if VISION_BACKEND == "openai":
        b64 = _pil_to_b64(img)
        resp = requests.post(
            f"{OPENAI_BASE}/chat/completions",
            headers={"Authorization": f"Bearer {OPENAI_API_KEY}"},
            json={
                "model": OPENAI_VISION_MODEL,
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    ],
                }],
                "max_tokens": 256,
            },
            timeout=120,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()

    import torch
    from qwen_vl_utils import process_vision_info

    model, processor = _load_local_vision()
    messages = [{
        "role": "user",
        "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}],
    }]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt"
    ).to("cuda")
    with torch.inference_mode():
        out_ids = model.generate(**inputs, max_new_tokens=256, do_sample=False)
    gen_ids = [o[len(i):] for i, o in zip(inputs.input_ids, out_ids)]
    return processor.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()


def _synthesize_report(question: str, findings: str, sources: List[Dict]) -> str:
    if not sources:
        return (
            f"### Imaging Findings\n{findings}\n\n"
            "### Clinical Guidance\nNo matching guideline chunks found in local knowledge base.\n\n"
            "> *Disclaimer: AI-assisted research output only; not a substitute for clinical diagnosis.*"
        )

    ctx = "\n\n".join(f"[{s['source']} | score={s['score']}]\n{s['text']}" for s in sources)
    if VISION_BACKEND == "openai" and OPENAI_API_KEY:
        try:
            resp = requests.post(
                f"{OPENAI_BASE}/chat/completions",
                headers={"Authorization": f"Bearer {OPENAI_API_KEY}"},
                json={
                    "model": OPENAI_TEXT_MODEL,
                    "messages": [{
                        "role": "user",
                        "content": (
                            "Synthesize a concise structured medical imaging report with inline [source] citations.\n"
                            f"Question: {question}\nVisual Findings: {findings}\n\nGuidelines:\n{ctx}"
                        ),
                    }],
                    "max_tokens": 384,
                },
                timeout=60,
            )
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"].strip()
        except Exception:
            pass

    citations = "\n".join(
        f"- **[{s['source']}]** ({s['title']}, relevance={s['score']}): {s['text'].splitlines()[0]}"
        for s in sources
    )
    return (
        f"### 1. Visual Findings (HuatuoGPT-Vision-7B)\n{findings}\n\n"
        f"### 2. Matched Clinical Guidelines\n{citations}\n\n"
        "### 3. Auxiliary Assessment\n"
        f"Based on the visual findings and cited guideline(s) ({', '.join(s['source'] for s in sources)}), "
        "correlate with patient history and follow the recommended diagnostic/windowing workup above.\n\n"
        "> *Disclaimer: Research & educational decision support only; not for standalone clinical diagnosis.*"
    )


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "vision_backend": VISION_BACKEND,
        "guideline_chunks": len(retriever.chunks),
        "window_presets": ["auto", *WINDOW_PRESETS.keys()],
    }


@app.post("/api/analyze")
async def analyze(
    file: UploadFile = File(...),
    question: str = Form("Describe the key imaging findings and clinical recommendations."),
    window_preset: str = Form("auto"),
    top_k: int = Form(3),
):
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty file uploaded.")

    t0 = time.time()
    suffix = Path(file.filename or "image.png").suffix.lower()
    if suffix == ".dcm":
        with tempfile.NamedTemporaryFile(suffix=".dcm", delete=False) as tmp:
            tmp.write(raw)
            tmp_path = tmp.name
        try:
            img = dicom_to_pil(tmp_path, preset=window_preset)
        finally:
            os.remove(tmp_path)
    else:
        img = Image.open(io.BytesIO(raw)).convert("RGB")

    findings = _run_vision(img, question)
    sources = retriever.search(f"{question} {findings}", top_k=top_k)
    report = _synthesize_report(question, findings, sources)
    elapsed = round(time.time() - t0, 3)

    return {
        "findings": findings,
        "sources": sources,
        "report": report,
        "preview_image_b64": _pil_to_b64(img),
        "elapsed_sec": elapsed,
        "vision_backend": VISION_BACKEND,
    }


if FRONTEND_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
