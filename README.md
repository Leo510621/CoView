# CoView

Private source recovery for the CoView multi-UAV visual collaboration project.

## Contents

- `src/api_pipeline/`: evidence selection, prompts, model generation/scoring, and rollout tooling.
- `src/coview_verl/`: CoView integration with verl, rewards/advantages, actor updates, checkpoints and campaign orchestration.
- `src/collab_vlm/`: collaboration protocol, evidence geometry, data structures and scoring helpers.
- `tests/`: 36 recovered test modules.
- `verl/`: four recovered project overlay files, **not** the complete upstream framework.
- `expV-l32-full270/`, `expV-l32-gate/`: recovered experiment configurations.
- `recovery-materials/`: supplementary server tools, local selector code, historical packaging and dataset construction scripts.
- `third_party/verl-v0.6.1/`: upstream license and notice.

## Recovery versions

The main branch assembles all code recovered for this upload. It preserves the R6 implementation without changing its training logic, and adds documentation and separately labelled source supplements.

- `recovery/2026-11-09`: the previously saved 89-file source release.
- `recovery/2026-11-13`: the 167-file recovery snapshot assembled from the November 11 R6 copy, supplemental server scripts, and local selector scripts.

These dates identify recovered copies. They do not establish the final contents of the failed GPU-server disk. The original server Git history is unavailable; the recovery commits were created after the failure.

## Runtime reconstruction

Read [DEPENDENCIES-AND-PROVENANCE.md](DEPENDENCIES-AND-PROVENANCE.md) before rebuilding an environment. The original migration used official verl v0.6.1. The recovered `verl/` files must be reconciled with a complete upstream checkout. Historical packaging and machine paths are retained as evidence; this upload does not assert a freshly validated runnable environment.

Original datasets/images, model weights, API credentials and training checkpoints are not included in this code repository. A separately retained `global_step_115` checkpoint was found during recovery; its resumption has not been tested. [RECOVERY.md](RECOVERY.md) records the sources.

## Upload verification

The recovered implementation files were preserved byte-for-byte. All recovered Python files were checked for syntax, and the upload was screened for credentials. No GPU training, evaluation, dataset generation or deployment was started during this backup.
