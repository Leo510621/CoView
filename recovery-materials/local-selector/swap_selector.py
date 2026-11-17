"""Point the selector at a local OpenAI-compatible endpoint. Reversible."""
import json, pathlib, sys, shutil
CFG = pathlib.Path(sys.argv[1])
MODE = sys.argv[2] if len(sys.argv) > 2 else "local"
LOCAL = {"model": "qwen32b", "base_url": "http://127.0.0.1:8001/v1",
         "reasoning_max_tokens": None,
         "prompt_usd_per_million": 0.0, "completion_usd_per_million": 0.0}
REMOTE = {"model": "qwen3.5-397b-a17b",
          "base_url": "https://llm-04uu7y6h87aog2gl.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
          "reasoning_max_tokens": 1024,
          "prompt_usd_per_million": 0.172, "completion_usd_per_million": 1.032}
cfg = json.loads(CFG.read_text())
if "selector_api" not in cfg:
    sys.exit("no selector_api section in " + str(CFG))
backup = CFG.with_suffix(".json.bak")
if not backup.exists():
    shutil.copy2(CFG, backup)
cfg["selector_api"].update(LOCAL if MODE == "local" else REMOTE)
CFG.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n")
print("selector ->", cfg["selector_api"]["model"], "@", cfg["selector_api"]["base_url"])
