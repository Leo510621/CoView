# Runtime reconstruction

Source became readable on the restored server on 24 November 2026. Its original training environment fails with an `invalid ELF header`. Build a fresh environment from a working Python interpreter; copying that environment or its native extensions is not a repair. Independent CPU installation and regression checks passed on macOS and Linux. No GPU or checkpoint-restore result is claimed here.

## CPU installation, including offline use

The [development installation](../CONTRIBUTING.md#development-environment) installs the portable CPU test dependencies. Configuration composition additionally needs Hydra. The example below uses Python 3.11, supported by [Hydra 1.3](https://hydra.cc/docs/1.3/intro/), in a new environment outside the repository.

For offline installation, first prepare a wheelhouse on a connected machine with the same OS, architecture, and Python version. From this repository root on that machine:

```sh
COVIEW_WHEELHOUSE=/absolute/path/to/wheelhouse
python -m pip wheel --wheel-dir "$COVIEW_WHEELHOUSE" \
  '.[dev]' 'hydra-core==1.3.2' 'setuptools>=68' wheel
```

Transfer the wheelhouse and source checkout to the offline machine. Choose an unused environment directory, then run from the repository root:

```sh
COVIEW_WHEELHOUSE=/absolute/path/to/wheelhouse
python3.11 -m venv ../coview-cpu-env-offline
source ../coview-cpu-env-offline/bin/activate
python -m pip install --no-index --find-links "$COVIEW_WHEELHOUSE" \
  'setuptools>=68' wheel
python -m pip install --no-index --find-links "$COVIEW_WHEELHOUSE" \
  --no-build-isolation -e '.[dev]' 'hydra-core==1.3.2'
python -m pip check
python -m pytest -q -rs
ruff check src tests
ruff format --check src tests
```

`--no-build-isolation` uses the build tools installed from the wheelhouse. A missing compatible wheel must be supplied before installation can succeed. These commands are reconstruction instructions, not a recorded passing result. The development environment does not include the full training framework or GPU stack.

## Complete upstream checkout and overlays

The recovered dependency is [verl v0.6.1](https://github.com/verl-project/verl/tree/v0.6.1). Obtain its complete source on a connected machine, then transfer the checkout if the target is offline:

```sh
git clone --branch v0.6.1 --depth 1 \
  https://github.com/verl-project/verl.git /absolute/path/to/verl-v0.6.1
```

From the CoView repository root, apply the four recovered overlays to that separate checkout:

```sh
COVIEW_REPO="$PWD"
export COVIEW_VERL_SOURCE=/absolute/path/to/verl-v0.6.1
git -C "$COVIEW_VERL_SOURCE" describe --tags --exact-match
cp "$COVIEW_REPO/patches/verl-v0.6.1/verl/utils/dataset/rl_dataset.py" \
  "$COVIEW_VERL_SOURCE/verl/utils/dataset/rl_dataset.py"
cp "$COVIEW_REPO/patches/verl-v0.6.1/verl/trainer/main_ppo.py" \
  "$COVIEW_VERL_SOURCE/verl/trainer/main_ppo.py"
cp "$COVIEW_REPO/patches/verl-v0.6.1/verl/trainer/ppo/ray_trainer.py" \
  "$COVIEW_VERL_SOURCE/verl/trainer/ppo/ray_trainer.py"
cp "$COVIEW_REPO/patches/verl-v0.6.1/verl/trainer/config/ppo_trainer.yaml" \
  "$COVIEW_VERL_SOURCE/verl/trainer/config/ppo_trainer.yaml"
git -C "$COVIEW_VERL_SOURCE" diff --check
git -C "$COVIEW_VERL_SOURCE" diff --stat
```

Use a fresh upstream checkout so these copies do not overwrite unrelated work. Preserve the upstream revision and overlay diff. The patch directory's `verl/version/version` is a provenance marker, not an additional code overlay. Do not add the partial patch directory to `PYTHONPATH`: the full framework and all configuration groups are required.

## Compose a configuration without training

With the CPU environment, Hydra, and complete patched upstream source available, this command writes a method JSON and resolved verl YAML. It does not initialize Ray, load model weights, call the selector, or train:

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
python -m coview_verl.config \
  --method-config configs/phase2_v011_full1200_collab2.json \
  --bundle-dir /absolute/path/to/historical-data-bundle \
  --output-root /absolute/path/to/new-config-output \
  --official-config-dir "$COVIEW_VERL_SOURCE/verl/trainer/config" \
  --max-steps 1
```

Choose a fresh output directory; existing configuration files are protected against overwriting. Passing `--official-config-dir` allows composition from the complete YAML tree without importing or installing the upstream training package. Composition wires paths and validates supported method settings; it does not establish that model, image, dataset, or service artifacts are present and usable.

The example uses the historical JSON now recovered under `configs/`. Its original model and service paths remain in the generated configuration. Adapt a reviewed copy for a new machine, preserving the archived original. The portable tests also retain a separately documented [synthetic fixture](../tests/fixtures/README.md).

## Training prerequisites and profile boundaries

The current [GPU requirements](../requirements-gpu.txt) preserve target versions from the server, including Torch 2.8.0, Transformers 4.56.1, and vLLM 0.11.0. They are a starting point rather than a complete environment lock. A fresh GPU environment also needs the patched upstream package, its dependencies, and compatible native extensions, including FlashAttention. Prepare GPU wheels for the actual Linux/Python/CUDA combination separately from the CPU wheelhouse. Run `python -m pip check` and verify imports of Torch, vLLM, FlashAttention, Ray, and verl from their intended locations before attempting a model run. An import failure, including an ELF error, leaves that environment unvalidated.

Original datasets/images, policy models/tokenizers/processors, selector service, and trusted checkpoint artifacts remain external. `COVIEW_MODEL_PATH` and `COVIEW_DATA_BUNDLE` select local artifacts for the relevant integration tests; `COVIEW_VERL_SOURCE` selects the complete patched checkout. See [test prerequisites](../tests/README.md). Integration tests require explicit `--run-integration` opt-in and fail when requested prerequisites are unavailable.

The composer reads split counts and scheduled training visits from the prepared bundle's `data-manifest.json`. With no bundle receipt, it uses the historical defaults of 1,200/150/150 episodes and 1,948 visits. `recovery-materials/server-2026-11-24/` separately retains `method-config.json`, `method-config-next.json`, and `profiles-next-run.json`; check their batching, reward settings, schedule references, and machine paths together.

The launcher sets `CUDA_VISIBLE_DEVICES=0`. The supported worker uses single-rank FSDP1 `NO_SHARD` with original parameters.

Use `coview-verl-train --config PATH` for a bounded stage such as the one-step configuration above. For a full campaign, the trainer and optimizer limits must match the method's `training.max_updates`, and the batches must cover the full visit schedule. The historical 1,948 visits at two questions per update yield 974 steps. The launcher checks these values before starting a worker. It runs the first update, restores for the second, and verifies both using the configured number of questions and rollouts. Final evaluation requires the declared last step's completion record and restart files.

The full campaign also checks that its declared VAL and TEST manifests exist before training. On the recovered server the archived 270-step profile's `data-v3-curriculum` directory contains TRAIN and VAL only. That profile needs its original TEST manifest for final evaluation.

Configuration generation stages both snapshots and publishes `verl-config.yaml` last. If the process is killed between publishing the two files, use a fresh output directory. Resume checks the training event log before appending. A malformed record reports its file and line for repair.

## Checkpoint integrity

After verl finishes saving a checkpoint, CoView hashes the model, optimizer, RNG, data cursor, adapter and other saved files. It publishes `SHA256SUMS` and records the manifest digest in the training event log. The current single-rank actor verifies each listed file before loading any tensors, including for trained-model evaluation. A mismatch names the file and stops the restore. Use an earlier complete checkpoint or a verified backup. Keep the manifest alongside the payloads when copying a checkpoint. To check a copy manually, run `sha256sum -c SHA256SUMS` inside its directory.

For an older checkpoint without a manifest, the original completion receipt and nonempty restart payloads permit a legacy restore. The framework log identifies that case as `legacy_size_only`. Successful byte verification is recorded as `sha256_verified`. An unsealed directory without a completion receipt cannot establish that a save finished.

## Periodic validation after a restart

verl schedules evaluation from the restored global training step. At `test_freq=40`, a training resume from step 120 checks that step's committed validation report before processing step 121. A complete report bound to the restored weights and validation manifest is reusable. A missing or unlinked report is measured with the restored weights. Resuming from step 113 proceeds to the ordinary step-120 validation; it does not backfill measurements for earlier weights. Historical unlinked reports at a due resume may be measured once to establish the association. Separate final evaluation still runs its own pass.

## Command reference and validation record

### Disk use during training

Before each rollout and checkpoint, the trainer checks free space on the destination filesystem. Below `actor_rollout_ref.coview.min_free_disk_gib` (default 20 GiB) it stops and records the step and available bytes in `disk-space-stop.json`. If the volume refuses writes, the receipt is printed to standard error. This is a free-space check at batch boundaries; writes can still fail within a batch.

At the start of each training step, `rollout_keep_steps` (default 5 under the same config key) retains the preceding five steps' full traces. Only attempts covered by a completed checkpoint in this version qualify for rotation. Steps 1–2, validation attempts and attempts containing a `keep-rollout` marker remain intact. Older eligible attempts keep `trajectories.jsonl` and their event logs; rotation removes their `artifacts/`, `regions/` and `samples/` directories. A `rollout-payloads-retired` marker records that the images and full sample traces are no longer available.

### Commands

The v0.6.1 validation loader uses the entire validation dataset as one batch if `data.val_batch_size` is unset. The CoView worker schedules the evidence requests for the batch concurrently. The composer sets this field to 1 to bound memory and selector concurrency on this runtime.

Frozen base/trained evaluations publish `evaluations/paired-val.json` and `paired-test.json`. Each report matches outcomes by episode ID, counts wins and losses, and gives the accuracy difference, its paired 95% confidence interval (Newcombe method 10), and the two-sided exact McNemar p-value. To compare two new-format passes on the same manifest, use `python -m coview_verl.evaluation BASE_REPORT TRAINED_REPORT`. With 80 questions, one changed answer moves accuracy by 1.25 percentage points. Power depends on the discordant-pair rate and the chosen significance and power levels. Treat intervals as question-level estimates under independent question pairs; repeated views of one scene can introduce dependence. [Paired interval derivation and reference values](https://www.site.uottawa.ca/~nat/Courses/csi5388/Newcombe.1998.pdf)

The console scripts `coview-verl-config`, `coview-verl-launch`, and `coview-verl-train` correspond to `coview_verl.config`, `coview_verl.launch`, and `coview_verl.main`. The config command only writes configuration; launch starts a detached campaign, and train starts a training stage. Their required arguments are respectively `--method-config --bundle-dir --output-root`, `--config --log`, and `--config`.

Other module commands are `coview_verl.data` for bundle validation/writing, `coview_verl.schedule` for schedule construction, `coview_verl.resume` for a receipt-based resume configuration, `coview_verl.audit` for evidence reports, `api_pipeline.working_dataset` for dataset preparation/audit, and `api_pipeline.sample_log` for trace inspection. Use `python -m MODULE --help` in its required environment. Dataset builders write artifacts; training/campaign commands start processes and may contact the configured selector.

Record the upstream revision and overlays, resolved dependencies, OS/CUDA/GPU details, model/dataset identities, exact configuration and command, and resulting receipts. Report CPU checks, configuration composition, GPU execution, and checkpoint restoration separately. Restoration must verify actor weights, optimizer state, RNG state, and the data cursor. The separately retained `global_step_115` checkpoint has not been restored by this recovery.

## Installation mode for training provenance

Install CoView with `python -m pip install -e .` from its version-controlled source checkout before launching training. Launch provenance derives its source identity from that checkout. A wheel installation supports library use and the packaging checks; a provenance-bearing training launch from wheel layout now fails explicitly before writing launch records. It cannot silently attribute a Python environment or unrelated directory to the experiment.
