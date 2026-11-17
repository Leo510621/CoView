# READ-ONLY probe 3: source reads + light network HEAD/GET. No torch import, no GPU, no writes outside /tmp none.
set +e
H=/home/news1; P="$H/learning to colloborate/coview"; R="$P/runs/phase2/expV-l32-full270"; M="$H/learning to colloborate/models/Qwen3.6-27B-FP8-ms"
T=$H/tfnew; K=$H/.cache/huggingface/hub/models--kernels-community--finegrained-fp8/snapshots/0fc209e04af4db8fb02cc9416d44a9a28d4b2c71
echo "== tf fp8 integration"; F=$T/transformers/integrations/finegrained_fp8.py; wc -l $F
grep -n "kernels\|get_kernel\|incompatible\|unavailable\|triton\|dequant\|def \|is_.*_available\|cuda.get_device_capability\|capability" $F | head -70
echo "== tf hub_kernels"; grep -n "finegrained\|version\|_MIN\|min_version\|0\.1[0-9]" $T/transformers/integrations/hub_kernels.py 2>/dev/null | head -40
grep -n "def is_kernels_available" -A12 $T/transformers/utils/import_utils.py | head -20
echo "== fp8 quantizer"; grep -n "dequantize\|kernels\|capability\|triton\|def " $T/transformers/quantizers/quantizer_finegrained_fp8.py | head -40
grep -n "dequantize\|class FineGrainedFP8Config" -A2 $T/transformers/utils/quantization_config.py | grep -i -A2 "fp8\|dequant" | head -30
echo "== kernel repo"; cat $K/build/torch-cuda/metadata.json; echo; head -40 $K/README.md
head -30 $K/build/torch-cuda/__init__.py; echo ...; cat $K/build/torch-cuda/_ops.py | head -30; grep -n "triton\|float8\|fp8e4\|tl.dot\|capability" $K/build/torch-cuda/matmul.py | head -25
echo "== kernels pkg 0.18.2 variant resolution"; ls $T/kernels; grep -rn "torch-cuda\|torch-universal\|def build_variant\|def _build_variant\|noarch\|cxx11\|def install_kernel\|incompatible\|torch_version\|metadata.json" $T/kernels/*.py | head -50
echo "== qwen3_5 modeling fallbacks"; Q=$T/transformers/models/qwen3_5/modeling_qwen3_5.py; wc -l $Q; grep -n "fla\b\|flash_linear\|causal_conv1d\|torch_chunk_gated_delta_rule\|is_fast_path_available\|fast path" $Q | head -20
echo "== verl 0.6.1"; V=$H/.venv-coview-verl-v012; cat $V/pyvenv.cfg; grep -iE "^Requires-Dist: (vllm|torch|transformers|sglang|ray|tensordict|flash)" $V/lib/python*/site-packages/verl-0.6.1.dist-info/METADATA
grep -rn "vllm.__version__\|version.parse(vllm\|vllm_version" $V/lib/python*/site-packages/verl --include=*.py | head -12
echo "== model dir non-weight files"; ls "$M" | grep -v "^layers-"; python3 -c "import json;d=json.load(open('$M/config.json'));print(d.get('architectures'),d.get('quantization_config',{}).get('weight_block_size'))"
echo "== selector config of live run"; for f in "$R"/method-config.json "$R"/*/method-config.json; do [ -f "$f" ] && { echo "-- $f"; python3 -c "import json,sys;d=json.load(open(sys.argv[1]));print(json.dumps(d.get('selector_api'),indent=0)[:1500]); print({k:d.get(k) for k in ['selector_backend','provider_history']})" "$f"; break; }; done
echo "== 397B / agreement evidence"; timeout 60 grep -rIl -i "397b\|397B\|agreement" $H/selector32b --include=*.py --include=*.json --include=*.md --include=*.txt --include=*.log -s | head -20
timeout 60 find "$P" -maxdepth 4 -not -path "*/runs/*" \( -iname "*agree*" -o -iname "*397*" -o -iname "*compare*" -o -iname "*crosscheck*" \) 2>/dev/null | head -20
echo "== network reachability"; for u in https://pypi.org/simple/vllm/ https://mirrors.aliyun.com/pypi/simple/vllm/ https://hf-mirror.com/api/models/Intel/Qwen3.6-27B-int4-AutoRound https://huggingface.co/api/models/Intel/Qwen3.6-27B-int4-AutoRound https://www.modelscope.cn/api/v1/models/Intel/Qwen3.6-27B-int4-AutoRound; do printf "%s " "$u"; curl -s -o /dev/null -m 12 -w "%{http_code} %{time_total}\n" "$u"; done
curl -s -m 20 https://mirrors.aliyun.com/pypi/simple/vllm/ | grep -o "vllm-0\.19\.1[^\"#<]*x86_64.whl" | head -2
