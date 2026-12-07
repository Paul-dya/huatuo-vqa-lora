import os
import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info

os.environ["HF_HUB_OFFLINE"] = "1"
model_path = os.path.expanduser("~/huatuo-intern/models/HuatuoGPT-Vision-7B-Qwen2.5VL")
test_img_path = os.path.expanduser("~/huatuo-intern/data/test.jpg")

model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    model_path,
    torch_dtype=torch.float16,       # V100 必须用 fp16，不能用 bf16
    attn_implementation="sdpa",      # V100 不支持 flash_attention_2
    use_kernels=False,               # 离线计算节点禁用 hub kernels 自动下载
    device_map="auto",
)
processor = AutoProcessor.from_pretrained(model_path)

messages = [{
    "role": "user",
    "content": [
        {"type": "image", "image": test_img_path},
        {"type": "text", "text": "请描述这张医学影像的主要发现，并给出可能的诊断方向。"}
    ]
}]

text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
image_inputs, video_inputs = process_vision_info(messages)
inputs = processor(text=[text], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt").to("cuda")

with torch.no_grad():
    out_ids = model.generate(**inputs, max_new_tokens=256)

gen_ids = [o[len(i):] for i, o in zip(inputs.input_ids, out_ids)]
print("=== 模型输出 ===")
print(processor.batch_decode(gen_ids, skip_special_tokens=True)[0])
print(f"峰值显存占用: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB")
