import os
import re
import glob
import json
import time
import argparse
import torch
from datasets import load_dataset
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
from rouge_score import rouge_scorer

os.environ["HF_HUB_OFFLINE"] = "1"

def normalize_text(s: str) -> str:
    s = str(s).strip().lower()
    s = re.sub(r"[^\w\s]", " ", s)
    return " ".join(s.split())

def extract_yes_no(pred: str) -> str:
    tokens = normalize_text(pred).split()
    if not tokens:
        return ""
    if tokens[0] in ("yes", "no"):
        return tokens[0]
    if "yes" in tokens[:5] and "no" not in tokens[:5]:
        return "yes"
    if "no" in tokens[:5] and "yes" not in tokens[:5]:
        return "no"
    return tokens[0]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lora_path", type=str, default=None)
    parser.add_argument("--output_prefix", type=str, default="baseline")
    parser.add_argument("--max_samples", type=int, default=0)
    args = parser.parse_args()

    model_path = os.path.expanduser("~/huatuo-intern/models/HuatuoGPT-Vision-7B-Qwen2.5VL")
    data_dir = os.path.expanduser("~/huatuo-intern/data/vqa-rad/data")
    out_dir = os.path.expanduser("~/huatuo-intern/outputs")
    os.makedirs(out_dir, exist_ok=True)

    test_files = sorted(glob.glob(os.path.join(data_dir, "test-*.parquet")))
    ds = load_dataset("parquet", data_files={"test": test_files}, split="test")
    if args.max_samples > 0:
        ds = ds.select(range(min(args.max_samples, len(ds))))

    print(f"Loading model from {model_path} (lora={args.lora_path})...", flush=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        attn_implementation="sdpa",
        use_kernels=False,
        device_map="auto",
    )
    if args.lora_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, os.path.expanduser(args.lora_path))
    model.eval()

    processor = AutoProcessor.from_pretrained(
        model_path,
        min_pixels=256 * 28 * 28,
        max_pixels=512 * 28 * 28,
    )

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    closed_total, closed_correct = 0, 0
    open_rougel_sum, open_total = 0.0, 0
    all_rougel_sum = 0.0
    preds_path = os.path.join(out_dir, f"{args.output_prefix}_preds.jsonl")

    t0 = time.time()
    with open(preds_path, "w", encoding="utf-8") as fout:
        for idx, ex in enumerate(ds):
            img = ex["image"].convert("RGB")
            q = ex["question"]
            gt = str(ex["answer"]).strip()
            gt_norm = normalize_text(gt)
            is_closed = gt_norm in ("yes", "no")

            prompt = (
                "Answer the medical VQA question concisely based on the image. "
                "If it is a yes/no question, start with Yes or No.\n"
                f"Question: {q}"
            )
            messages = [{
                "role": "user",
                "content": [
                    {"type": "image", "image": img},
                    {"type": "text", "text": prompt},
                ],
            }]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            image_inputs, video_inputs = process_vision_info(messages)
            inputs = processor(
                text=[text], images=image_inputs, videos=video_inputs,
                padding=True, return_tensors="pt"
            ).to("cuda")

            with torch.inference_mode():
                out_ids = model.generate(**inputs, max_new_tokens=64, do_sample=False)

            gen_ids = [o[len(i):] for i, o in zip(inputs.input_ids, out_ids)]
            pred = processor.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()

            rouge_l = scorer.score(gt_norm, normalize_text(pred))["rougeL"].fmeasure
            all_rougel_sum += rouge_l

            correct = None
            if is_closed:
                closed_total += 1
                pred_yn = extract_yes_no(pred)
                correct = (pred_yn == gt_norm)
                if correct:
                    closed_correct += 1
            else:
                open_total += 1
                open_rougel_sum += rouge_l

            rec = {
                "idx": idx,
                "question": q,
                "gt": gt,
                "pred": pred,
                "type": "closed" if is_closed else "open",
                "correct": correct,
                "rougeL": round(rouge_l, 4),
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

            if (idx + 1) % 50 == 0 or (idx + 1) == len(ds):
                elapsed = time.time() - t0
                print(
                    f"[{idx+1}/{len(ds)}] elapsed={elapsed:.1f}s "
                    f"closed_acc={closed_correct/max(closed_total,1):.4f} "
                    f"open_rougeL={open_rougel_sum/max(open_total,1):.4f}",
                    flush=True,
                )

    total_time = time.time() - t0
    summary = {
        "prefix": args.output_prefix,
        "lora_path": args.lora_path,
        "total_samples": len(ds),
        "closed_total": closed_total,
        "closed_correct": closed_correct,
        "closed_acc": round(closed_correct / max(closed_total, 1), 4),
        "open_total": open_total,
        "open_rougeL": round(open_rougel_sum / max(open_total, 1), 4),
        "overall_rougeL": round(all_rougel_sum / max(len(ds), 1), 4),
        "total_time_sec": round(total_time, 2),
        "avg_latency_sec": round(total_time / max(len(ds), 1), 3),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 2),
    }
    summary_path = os.path.join(out_dir, f"{args.output_prefix}_metrics.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("=== SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
