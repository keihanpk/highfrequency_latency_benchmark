#!/usr/bin/env bash
set -euo pipefail

cd /p/home/jusers/pakseresht1/juwels/Projects/highfrequency_latency_benchmark
uv run vl-bench-plot \
  --input "artifacts/tiny_mlp_512tokens::tiny_mlp_512tokens::tab:blue::8" \
  --input "artifacts/normal_mlp_512tokens::normal_mlp_512tokens::tab:purple::8" \
  --input "artifacts/zero_mlp_512tokens::zero_mlp_512tokens::tab:purple::8" \
  --input "artifacts/normal_mlp_projection_512tokens::normal_mlp_projection_512tokens::tab:red::8" \
  --output-dir final_plots/tiny_mlp_512tokens-vs-normal_mlp_512tokens-vs-zero_mlp_512tokens-vs-normal_mlp_projection_512tokens

# uv run vl-bench-plot \
#   --input "artifacts/tiny_mlp_v2::tiny_mlp_v2::tab:blue::8" \
#   --input "artifacts/normal_mlp_v2::normal_mlp_v2::tab:purple::8" \
#   --input "artifacts/zero_mlp_v2::zero_mlp_v2::tab:orange::8" \
#   --output-dir final_plots/tiny_mlp_v2-vs-normal_mlp_v2-vs-zero_mlp_v2

# uv run vl-bench-plot \
#   --input "artifacts/2_b_new::Qwen3-VL-2B::tab:blue::2" \
#   --input "artifacts/4_b_new::Qwen3-VL-4B::tab:purple::4" \
#   --input "artifacts/8_b_new::Qwen3-VL-8B::tab:orange::8" \
#   --input "artifacts/32_b_new::Qwen3-VL-32B::tab:red::32" \
#   --output-dir final_plots/model-size-new-16img

# uv run vl-bench-plot \
#    --input "artifacts/1_img::1 image context::tab:blue::8" \
#    --input "artifacts/2_img::2 image context::tab:purple::8" \
#    --input "artifacts/4_img::4 image context::tab:orange::8" \
#    --input "artifacts/8_img::8 image context::tab:green::8" \
#    --input "artifacts/16_img::16 image context::tab:red::8" \
#    --input "artifacts/24_img::24 image context::tab:pink::8" \
#    --output-dir final_plots/context-size-new
