#!/bin/bash
# ==================================================================
#  launch_sglang.sh
#  Qwen3.8-27B NVFP4 + DFlash2 on a single RTX 5090 32GB
#  Cookbook Low-Latency recipe (SSM bfloat16) — validated 2026-08:
#    158 tok/s decode, 5.4 ms TPOT, 48,188-token KV pool
#  See README.md for the full context-wall analysis.
# ==================================================================
set -euo pipefail

MODEL_PATH="${MODEL_PATH:-$HOME/models/Qwen3.8-27B-NVFP4}"
DRAFT_PATH="${DRAFT_PATH:-$HOME/models/Qwen3.8-27B-DFlash2}"
PORT="${PORT:-30000}"

# Avoid OOM from fragmentation during FlashInfer autotune
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ulimit -l unlimited

exec python -m sglang.launch_server \
  --trust-remote-code \
  --model-path "$MODEL_PATH" \
  --served-model-name qwen3.8-27b \
  --kv-cache-dtype fp8_e4m3 \
  --mem-fraction-static 0.91 \
  --attention-backend flashinfer \
  --max-running-requests 1 \
  --cuda-graph-max-bs 1 \
  --reasoning-parser qwen3 \
  --tool-call-parser qwen3_coder \
  --mamba-full-memory-ratio 6.08 \
  --host 0.0.0.0 --port "$PORT" \
  --speculative-algorithm DFLASH \
  --speculative-draft-model-path "$DRAFT_PATH" \
  --speculative-num-draft-tokens 8 \
  --chunked-prefill-size 1024 \
  --mamba-radix-cache-strategy extra_buffer \
  --mamba-ssm-dtype bfloat16
