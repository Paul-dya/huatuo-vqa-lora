import os
import glob
import json
import time
import math
import torch
from datasets import load_dataset
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor, get_cosine_schedule_with_warmup
from qwen_vl_utils import process_vision_info
from peft import LoraConfig, get_peft_model

os.environ["HF_HUB_OFFLINE"] = "1"

def main():
    model_path = os.path.expanduser("~/huatuo-intern/models/HuatuoGPT-Vision-7B-Qwen2.5VL")
    data_dir = os.path.expanduser("~/huatuo-intern/data/vqa-rad/data")
    save_dir = os.path.expanduser("~/huatuo-intern/outputs/lora_vqa_rad")
    os.makedirs(save_dir, exist_ok=True)

    train_files = sorted(glob.glob(os.path.join(data_dir, "train-*.parquet")))
    ds = load_dataset("parquet", data_files={"train": train_files}, split="train")
    print(f"Loaded VQA-RAD train split: {len(ds)} samples", flush=True)

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        attn_implementation="sdpa",
        use_kernels=False,
    ).to("cuda")

    model.config.use_cache = False
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(model, lora_config)

    # Keep trainable LoRA weights in FP32 so GradScaler can unscale cleanly
    trainable_params = []
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
            trainable_params.append(p)

    model.print_trainable_parameters()

    processor = AutoProcessor.from_pretrained(
        model_path,
        min_pixels=256 * 28 * 28,
        max_pixels=512 * 28 * 28,
    )

    epochs = 3
    grad_accum = 8
    lr = 1e-4
    total_opt_steps = math.ceil(len(ds) / grad_accum) * epochs
    warmup_steps = max(1, int(0.05 * total_opt_steps))

    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_opt_steps)
    scaler = torch.amp.GradScaler("cuda")

    model.train()
    history = []
    t0 = time.time()
    opt_step = 0

    for epoch in range(1, epochs + 1):
        ds_shuffled = ds.shuffle(seed=42 + epoch)
        running_loss = 0.0
        log_steps = 0
        epoch_loss_sum = 0.0
        optimizer.zero_grad(set_to_none=True)

        for idx, ex in enumerate(ds_shuffled):
            img = ex["image"].convert("RGB")
            q = ex["question"]
            ans = str(ex["answer"]).strip()

            prompt = (
                "Answer the medical VQA question concisely based on the image. "
                "If it is a yes/no question, start with Yes or No.\n"
                f"Question: {q}"
            )
            user_msg = [{
                "role": "user",
                "content": [
                    {"type": "image", "image": img},
                    {"type": "text", "text": prompt},
                ],
            }]
            full_msg = user_msg + [{
                "role": "assistant",
                "content": [{"type": "text", "text": ans}],
            }]

            prompt_text = processor.apply_chat_template(user_msg, tokenize=False, add_generation_prompt=True)
            full_text = processor.apply_chat_template(full_msg, tokenize=False, add_generation_prompt=False)
            image_inputs, video_inputs = process_vision_info(user_msg)

            prompt_inputs = processor(
                text=[prompt_text], images=image_inputs, videos=video_inputs,
                padding=True, return_tensors="pt"
            )
            full_inputs = processor(
                text=[full_text], images=image_inputs, videos=video_inputs,
                padding=True, return_tensors="pt"
            )
            prompt_len = prompt_inputs["input_ids"].shape[1]

            labels = full_inputs["input_ids"].clone()
            labels[:, :prompt_len] = -100
            if processor.tokenizer.pad_token_id is not None:
                labels[labels == processor.tokenizer.pad_token_id] = -100

            full_inputs = {k: v.to("cuda") for k, v in full_inputs.items()}
            labels = labels.to("cuda")

            with torch.amp.autocast("cuda", dtype=torch.float16):
                outputs = model(**full_inputs, labels=labels)
                raw_loss = outputs.loss
                loss = raw_loss / grad_accum

            scaler.scale(loss).backward()
            running_loss += raw_loss.item()
            epoch_loss_sum += raw_loss.item()
            log_steps += 1

            is_step = ((idx + 1) % grad_accum == 0) or ((idx + 1) == len(ds_shuffled))
            if is_step:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                opt_step += 1

                if opt_step % 25 == 0 or (idx + 1) == len(ds_shuffled):
                    avg_l = running_loss / max(log_steps, 1)
                    vram = torch.cuda.max_memory_allocated() / 1024**3
                    print(
                        f"Epoch {epoch}/{epochs} | sample {idx+1}/{len(ds_shuffled)} "
                        f"| opt_step {opt_step}/{total_opt_steps} | loss={avg_l:.4f} "
                        f"| lr={scheduler.get_last_lr()[0]:.2e} | peak_vram={vram:.2f}GB "
                        f"| elapsed={time.time()-t0:.1f}s",
                        flush=True,
                    )
                    history.append({
                        "epoch": epoch,
                        "opt_step": opt_step,
                        "loss": round(avg_l, 4),
                        "lr": scheduler.get_last_lr()[0],
                        "peak_vram_gb": round(vram, 2),
                    })
                    running_loss = 0.0
                    log_steps = 0

        print(f"=== Epoch {epoch} avg_loss={epoch_loss_sum/len(ds_shuffled):.4f} ===", flush=True)

    model.save_pretrained(save_dir)
    processor.save_pretrained(save_dir)
    meta = {
        "epochs": epochs,
        "grad_accum": grad_accum,
        "lr": lr,
        "lora_r": 16,
        "lora_alpha": 32,
        "total_time_sec": round(time.time() - t0, 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 2),
        "history": history,
    }
    with open(os.path.join(save_dir, "train_history.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print("=== TRAINING COMPLETE ===", flush=True)
    print(json.dumps({k: v for k, v in meta.items() if k != "history"}, indent=2))

if __name__ == "__main__":
    main()
