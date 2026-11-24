#!/bin/bash
# Serve the local selector on both GPUs (TP=2). Training must be stopped.
set -e
M="${MODEL:-/home/news1/learning to colloborate/models/Qwen2.5-VL-32B-Instruct-AWQ}"
PORT=${PORT:-8001}
GPU=${GPU:-0,1}
TP=${TP:-2}
MAXLEN=${MAXLEN:-16384}
CU12=${CU12:-/usr/local/cuda-12.2}
export CUDA_HOME="$CU12"
export PATH="$CU12/bin:$PATH"
ATTN=${ATTN:-FLASH_ATTN}
exec env CUDA_VISIBLE_DEVICES="$GPU" VLLM_ATTENTION_BACKEND="$ATTN" \
  TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 \
  /home/news1/.venv-coview-verl-v012/bin/python -m vllm.entrypoints.openai.api_server \
  --model "$M" --served-model-name qwen32b --port "$PORT" \
  --tensor-parallel-size "$TP" --gpu-memory-utilization ${GPUUTIL:-0.88} \
  --max-model-len "$MAXLEN" ${EAGER:+--enforce-eager} ${CPUOFF:+--cpu-offload-gb $CPUOFF} \
  --limit-mm-per-prompt '{"image":4,"video":0}' \
  --max-num-seqs ${MAXSEQS:-8}
