"""Write the stage config that restarts a run from its latest complete checkpoint.

The checkpoint is chosen by completion receipts (campaign.latest_complete_checkpoint),
never by a directory name or latest_checkpointed_iteration.txt, so a checkpoint
whose save was interrupted is skipped. Only the resume fields change; the
provenance ledger then refuses the launch if anything else differs.
"""

import argparse
import json
from pathlib import Path
import time


def resume_stage(run_root, base_config="verl-config.yaml"):
    from omegaconf import OmegaConf
    from coview_verl.campaign import latest_complete_checkpoint

    root = Path(run_root).resolve()
    base = OmegaConf.load(root / base_config)
    if Path(base.actor_rollout_ref.coview.output_root).resolve() != root:
        raise ValueError("the base config belongs to another run root")
    target = int(base.trainer.total_training_steps)
    checkpoint, step = latest_complete_checkpoint(root, target)
    if step >= target:
        raise RuntimeError(f"run already holds its final complete checkpoint (step {step})")
    stage = OmegaConf.create(OmegaConf.to_container(base, resolve=True))
    stage.trainer.resume_mode = "resume_path"
    stage.trainer.resume_from_path = str(checkpoint)
    path = root / f"resume-from-step-{step:06d}-{time.time_ns()}.yaml"
    OmegaConf.save(stage, path, resolve=True)
    return {
        "config": str(path),
        "checkpoint": str(checkpoint),
        "global_step": step,
        "next_step": step + 1,
        "total_training_steps": target,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="run root holding verl-config.yaml")
    parser.add_argument("--base-config", default="verl-config.yaml")
    args = parser.parse_args(argv)
    print(json.dumps(resume_stage(args.run, args.base_config)))


if __name__ == "__main__":
    main()
