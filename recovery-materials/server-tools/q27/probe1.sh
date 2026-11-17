# READ-ONLY probe: file reads + metadata only; no torch import, no GPU kernels.
set +e
P="/home/news1/learning to colloborate/coview"; R="$P/runs/phase2/expV-l32-full270"
echo "== host"; date; nproc; free -m | sed -n 1,3p; df -h /home/news1 | tail -1
echo "== driver"; cat /proc/driver/nvidia/version
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu,compute_cap --format=csv,noheader
echo "== run"; cat "$R/supervisor/status.json" 2>/dev/null | head -c 1500; echo
grep -o "step:[0-9]* - " "$R"/train*.log 2>/dev/null | tail -1
echo "== cuda toolchains"; ls -d /usr/local/cuda* 2>/dev/null; readlink -f /usr/local/cuda
echo "== selector serve"; cat /home/news1/selector32b/serve.sh 2>/dev/null
echo "== model dirs"; ls -la /home/news1/models 2>/dev/null; find /home/news1 -maxdepth 4 -type d -iname "*qwen3*" 2>/dev/null | grep -v "/proc" | head -30
