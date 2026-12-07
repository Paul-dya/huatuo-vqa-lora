#!/bin/bash
#SBATCH -J huatuo_eval_lora
#SBATCH -A free
#SBATCH -p gpu2Q
#SBATCH -q normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH -o /public/home/%u/huatuo-intern/logs/%x_%j.out

module load CUDA/12.3.1 anaconda3/2024
source activate huatuo
export HF_HUB_OFFLINE=1

nvidia-smi
python ~/huatuo-intern/scripts/eval_vqa.py --lora_path ~/huatuo-intern/outputs/lora_vqa_rad --output_prefix lora_r16
