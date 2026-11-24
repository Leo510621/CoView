"""Launch one declared official-verl stage against the local vLLM selector."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone, timedelta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--log", required=True)
    parser.add_argument("--continue-full-from")
    args = parser.parse_args()
    from coview_verl.campaign import load_campaign_config

    load_campaign_config(args.config)  # Report a cap mismatch before detaching the campaign.
    env = os.environ.copy()
    env.pop("DASHSCOPE_API_KEY", None)
    # Offline by default: it needs no account and can be synced later with
    # `wandb sync`. Set WANDB_MODE=online plus WANDB_API_KEY to stream instead.
    env.update(
        CUDA_VISIBLE_DEVICES="0",
        VLLM_ATTENTION_BACKEND="FLASH_ATTN",
        TOKENIZERS_PARALLELISM="false",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUNBUFFERED="1",
        WANDB_MODE=os.environ.get("WANDB_MODE", "offline"),
        WANDB_DIR=str(Path(args.log).parent / "metrics"),
        WANDB_SILENT="true",
    )
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
    log = Path(args.log)
    log.parent.mkdir(parents=True, exist_ok=True)
    if log.exists():
        raise FileExistsError("preserve previous launch logs")
    command = [sys.executable, "-m", "coview_verl.campaign", "--config", args.config]
    if args.continue_full_from:
        command.extend(["--continue-full-from", args.continue_full_from])
    with log.open("x") as output:
        child = subprocess.Popen(
            command,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    result = {
        "at": datetime.now(timezone(timedelta(hours=8))).isoformat(),
        "pid": child.pid,
        "config": args.config,
        "log": str(log),
        "continue_full_from": args.continue_full_from,
        "selector": "local_vllm",
        "physical_gpu": 0,
    }
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
