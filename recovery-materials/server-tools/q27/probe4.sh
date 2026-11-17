# READ-ONLY probe 4: file reads only.
set +e
H=/home/news1; T=$H/tfnew; M="$H/learning to colloborate/models/Qwen3.6-27B-FP8-ms"; E=$H/anaconda3/envs/verl/lib/python3.12/site-packages
echo "== kernels bounds"; grep -rn "KERNELS_MIN_VERSION\s*=\|KERNELS_MAX_VERSION\s*=" $T/transformers/ | head; cat $T/kernels-0.18.2.dist-info/WHEEL; grep -i "^Requires-Dist" $T/kernels-0.18.2.dist-info/METADATA | head
cat $T/kernels-0.18.2.dist-info/INSTALLER 2>/dev/null; ls -la --time-style=long-iso $T | sed -n 2,4p
echo "== loader"; sed -n 87,140p $T/transformers/integrations/finegrained_fp8.py
grep -n "finegrained" -B3 -A8 $T/transformers/integrations/hub_kernels.py | head -40
echo "== fp8 quantizer validate_environment"; sed -n 28,60p $T/transformers/quantizers/quantizer_finegrained_fp8.py
echo "== weight sizes"; python3 -c "import json;d=json.load(open('$M/model.safetensors.index.json'));print('total_size',d.get('metadata',{}).get('total_size'))"; ls -la "$M"/outside.safetensors "$M"/mtp.safetensors "$M"/layers-0.safetensors "$M"/layers-3.safetensors
echo "== chat template gen prompt"; grep -n "add_generation_prompt" -A8 "$M/chat_template.jinja" | head -20
echo "== vllm 0.11 registry"; grep -n "Qwen3_5\|Qwen3Next\|Qwen3VL" $E/vllm/model_executor/models/registry.py | head
echo "== sel_ab.log"; L=$H/selector32b/logs/sel_ab.log; wc -l $L; head -40 $L; echo ...; tail -40 $L
echo "== experiments a/b"; for f in $H/selector32b/backup-pre-full1408-20261111/experiments/a.json $H/selector32b/backup-pre-full1408-20261111/experiments/b.json; do python3 -c "
import json,sys
d=json.load(open(sys.argv[1]))
def sk(x,depth=0):
    if isinstance(x,dict): return {k:(sk(v,depth+1) if depth<1 else type(v).__name__) for k,v in list(x.items())[:25]}
    if isinstance(x,list): return ['list',len(x)]
    return x if not isinstance(x,str) else x[:120]
print(sys.argv[1]); print(json.dumps(sk(d),ensure_ascii=False)[:2500])" "$f"; done
grep -n -i "397" $H/selector32b/backup-pre-full1408-20261111/method-config.json | head -5
echo "== replay_vllm.py header"; head -50 $H/selector32b/replay_vllm.py
