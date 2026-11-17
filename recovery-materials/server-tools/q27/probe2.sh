# READ-ONLY probe 2: file reads, dist-info metadata, grep. No torch import, no GPU use, no writes.
set +e
H=/home/news1; P="$H/learning to colloborate/coview"; R="$P/runs/phase2/expV-l32-full270"; M="$H/learning to colloborate/models"
E=$H/anaconda3/envs/verl/lib/python3.12/site-packages; T=$H/tfnew
echo "== run (read only)"; grep -ho "step:[0-9]* - " "$R"/train*.log 2>/dev/null | sort -t: -k2 -n | tail -1; ls "$R/checkpoints" 2>/dev/null | tr '\n' ' '; echo
echo "== os"; ldd --version | head -1; lsb_release -ds 2>/dev/null; python3 --version; grep -m1 -o "avx512[a-z]*" /proc/cpuinfo | head -1; grep -m1 "model name" /proc/cpuinfo
echo "== nvcc"; for c in 12.1 12.2; do /usr/local/cuda-$c/bin/nvcc --version 2>/dev/null | tail -1; done
echo "== models"; ls -la "$M"; du -sh "$M/Qwen3.6-27B-FP8-ms" 2>/dev/null; ls "$M/Qwen3.6-27B-FP8-ms" | head -30; ls "$M/Qwen3.6-27B-FP8-ms" | wc -l
for d in "$M"/*AWQ* "$M"/*awq* $H/.cache/modelscope/hub/models/*/*27B*; do [ -d "$d" ] && { echo "-- $d"; ls -la "$d" | head -20; }; done
echo "== hf cache"; ls $H/.cache/huggingface/hub 2>/dev/null | head -50; du -sh $H/.cache/huggingface/hub/models--*Qwen3.6* 2>/dev/null
echo "== finegrained kernel cache"; for d in $(find $H/.cache -maxdepth 4 -iname "*finegrained*" 2>/dev/null); do echo "-- $d"; find "$d" -maxdepth 6 | head -60; done
echo "== env versions (verl env)"; ls $E | grep -iE "^(torch|triton|vllm|transformers|verl|flash_attn|flash_linear|fla|causal_conv1d|kernels|compressed_tensors|accelerate|huggingface_hub|xformers|flashinfer|safetensors|autoawq|auto_round|gptqmodel|llmcompressor|optimum)[-_].*dist-info" ; grep -E "^(__version__|cuda|git_version)" $E/torch/version.py
echo "== tfnew contents"; ls $T | head -80; ls $T | grep -i dist-info
echo "== venv-coview-verl-v012"; ls $H/.venv-coview-verl-v012/lib/python*/site-packages 2>/dev/null | grep -iE "^(torch|vllm|transformers|verl|triton)-.*dist-info"
echo "== verl requires"; grep -iE "^Requires-Dist: (vllm|torch|transformers|sglang|ray|tensordict)" $E/verl-*.dist-info/METADATA 2>/dev/null; grep -rn "vllm_version\|0\.11\|0\.10\|version.parse(vllm" $E/verl/third_party/vllm/__init__.py 2>/dev/null | head -12
echo "== pip/hf config"; cat $H/.pip/pip.conf $H/.config/pip/pip.conf /etc/pip.conf 2>/dev/null; env | grep -iE "HF_ENDPOINT|HF_HOME|MODELSCOPE" ; grep -h "HF_ENDPOINT" $H/.bashrc 2>/dev/null
echo "== history"; grep -n -iE "27B|finegrained|kernels|tfnew|Qwen3.6|qwen3_5" $H/.bash_history 2>/dev/null | tail -40
echo "== 27B scripts/logs"; timeout 30 find $H -maxdepth 3 \( -iname "*27b*" -o -iname "*qwen36*" -o -iname "*qwen3.6*" -o -iname "*397*" \) -not -path "*/site-packages/*" 2>/dev/null | head -40
echo "== selector32b tree"; ls $H/selector32b | head -60
