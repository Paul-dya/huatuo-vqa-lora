"""Side-by-side Gradio demo comparing Zero-shot Base vs LoRA fine-tuned HuatuoGPT-Vision-7B."""

import os
import time
from typing import Tuple
import torch
import gradio as gr
from PIL import Image
from peft import PeftModel
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info

from dicom_preprocess import WINDOW_PRESETS, dicom_to_pil

os.environ["HF_HUB_OFFLINE"] = "1"

MODEL_PATH = os.environ.get(
    "HUATUO_MODEL_PATH",
    os.path.expanduser("~/huatuo-intern/models/HuatuoGPT-Vision-7B-Qwen2.5VL"),
)
LORA_PATH = os.environ.get(
    "HUATUO_LORA_PATH",
    os.path.expanduser("~/huatuo-intern/outputs/lora_vqa_rad"),
)

model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.float16,
    attn_implementation="sdpa",
    use_kernels=False,
    device_map="auto",
)
model = PeftModel.from_pretrained(model, LORA_PATH)
model.eval()

processor = AutoProcessor.from_pretrained(
    MODEL_PATH,
    min_pixels=256 * 28 * 28,
    max_pixels=512 * 28 * 28,
)


def _generate_one(img: Image.Image, prompt: str) -> Tuple[str, float]:
    messages = [{
        "role": "user",
        "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}],
    }]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt"
    ).to("cuda")
    t0 = time.time()
    with torch.inference_mode():
        out_ids = model.generate(**inputs, max_new_tokens=128, do_sample=False)
    dt = time.time() - t0
    gen_ids = [o[len(i):] for i, o in zip(inputs.input_ids, out_ids)]
    return processor.batch_decode(gen_ids, skip_special_tokens=True)[0].strip(), dt


def compare_models(file_path: str, question: str, window_preset: str):
    if not file_path or not question.strip():
        return None, "Please upload an image/DICOM and enter a question.", "", ""

    if file_path.lower().endswith(".dcm"):
        img = dicom_to_pil(file_path, preset=window_preset)
    else:
        img = Image.open(file_path).convert("RGB")

    prompt = (
        "Answer the medical VQA question concisely based on the image. "
        "If it is a yes/no question, start with Yes or No.\n"
        f"Question: {question.strip()}"
    )

    with model.disable_adapter():
        base_ans, base_dt = _generate_one(img, prompt)
    lora_ans, lora_dt = _generate_one(img, prompt)
    vram_gb = torch.cuda.max_memory_allocated() / 1024**3
    stats = f"Zero-shot: {base_dt:.2f}s | LoRA: {lora_dt:.2f}s | Peak VRAM: {vram_gb:.2f} GB"
    return img, base_ans, lora_ans, stats


demo = gr.Interface(
    fn=compare_models,
    inputs=[
        gr.File(label="Upload Medical Image (.png/.jpg) or DICOM (.dcm)", type="filepath"),
        gr.Textbox(label="Medical VQA Question", placeholder="e.g., are regions of the brain infarcted?"),
        gr.Dropdown(choices=["auto", *WINDOW_PRESETS.keys()], value="auto", label="DICOM Window Preset"),
    ],
    outputs=[
        gr.Image(label="Preprocessed Input Image", type="pil"),
        gr.Textbox(label="Zero-shot Base (HuatuoGPT-Vision-7B)", lines=5),
        gr.Textbox(label="LoRA Fine-tuned (VQA-RAD r=16)", lines=5),
        gr.Textbox(label="Latency & VRAM Stats"),
    ],
    title="HuatuoGPT-Vision-7B: Zero-shot vs LoRA (V100S-32GB)",
    description="Single-GPU comparison using PEFT adapter toggling (~16 GB VRAM). Supports PNG/JPG and DICOM (.dcm) with HU windowing.",
)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
