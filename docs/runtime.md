# Running CoView

Configuration composition uses Hydra and the full verl configuration tree. GPU training requires a prepared CoView data bundle, local model weights and a running evidence selector. End-to-end GPU training and checkpoint resumption remain unverified for this checkout. [CPU test setup](../README.md#run-the-cpu-tests)

## Prepare verl

From the CoView repository root, clone the pinned release into a new sibling directory and copy the four CoView modifications into it.

```sh
export COVIEW_VERL_SOURCE="$PWD/../verl-v0.6.1"
git clone --branch v0.6.1 --depth 1 \
  https://github.com/verl-project/verl.git "$COVIEW_VERL_SOURCE"

for file in utils/dataset/rl_dataset.py trainer/main_ppo.py \
            trainer/ppo/ray_trainer.py trainer/config/ppo_trainer.yaml
do
  cp "patches/verl-v0.6.1/verl/$file" "$COVIEW_VERL_SOURCE/verl/$file"
done
git -C "$COVIEW_VERL_SOURCE" diff --stat
```

Use this checkout for both configuration and training. The four replacement files depend on the rest of the framework. [CoView modifications](../patches/verl-v0.6.1/) · [verl v0.6.1 source](https://github.com/verl-project/verl/tree/v0.6.1)

## Compose a one-step configuration

In the environment containing CoView, install Hydra. Choose local paths for the prepared data bundle and a fresh output directory. In a copy of the method profile, set `model` to the local policy model directory and set `selector_api.model` and `selector_api.base_url` to the name and URL of the served selector. The composer sets the episode and output paths from the command line.

```sh
python -m pip install 'hydra-core==1.3.2'
cp configs/phase2_v011_full1200_collab2.json ../coview-method.json
# Edit ../coview-method.json for the model and selector on your system.
export COVIEW_DATA_BUNDLE=/absolute/path/to/episode-bundle
export COVIEW_RUN="$PWD/../coview-one-step"

coview-verl-config \
  --method-config ../coview-method.json \
  --bundle-dir "$COVIEW_DATA_BUNDLE" \
  --output-root "$COVIEW_RUN" \
  --official-config-dir "$COVIEW_VERL_SOURCE/verl/trainer/config" \
  --max-steps 1
```

This writes `method-config.json` and `verl-config.yaml`. Composition can run on CPU before the weights or images are available. Existing output configurations are protected from overwrite.

## Train on a GPU

The policy worker uses a single GPU with FSDP1 and LoRA. The selector runs as a separate service and must accept multimodal requests at its OpenAI-compatible chat completions endpoint. The example profile uses Qwen2.5-VL-7B-Instruct for the policy. Supply its weights, tokenizer and processor locally.

Prepare the CUDA and native dependencies for the host, including FlashAttention, and install Ray. The target versions include PyTorch 2.8.0, Transformers 4.56.1 and vLLM 0.11.0. The Python requirements cover only part of the GPU environment. [CoView GPU requirements](../requirements-gpu.txt) · [Upstream installation guide for this release](https://github.com/verl-project/verl/blob/v0.6.1/docs/start/install.rst)

After provisioning the framework dependencies, install the patched checkout and CoView in the GPU environment. The training process records the revision of the editable CoView checkout.

```sh
python -m pip install -r requirements-gpu.txt
python -m pip install --no-deps -e "$COVIEW_VERL_SOURCE"
python -m pip install -e .
python -m pip check
```

Start the local vLLM selector in a separate terminal. This example places the 32B selector on GPUs 1 and 2 and reserves GPU 0 for the policy. Adjust the GPU IDs and tensor-parallel size to the hardware available for serving. The matching method settings are `selector_backend=local_vllm`, `selector_api.model=qwen32b` and `selector_api.base_url=http://127.0.0.1:8001/v1`.

```sh
SELECTOR_MODEL=/absolute/path/to/Qwen2.5-VL-32B-Instruct-AWQ
SELECTOR_GPUS=1,2
SELECTOR_TP=2
CUDA_VISIBLE_DEVICES="$SELECTOR_GPUS" python -m vllm.entrypoints.openai.api_server \
  --model "$SELECTOR_MODEL" --served-model-name qwen32b --host 127.0.0.1 --port 8001 \
  --tensor-parallel-size "$SELECTOR_TP" --limit-mm-per-prompt '{"image":4,"video":0}'
```

The bundle must contain `train.jsonl`, `val.jsonl`, `test.jsonl` and `train-schedule.json` plus accessible images. For the supplied profile, the following command prepares the bundle from canonical manifests. It validates 1,200 training, 150 validation and 150 test episodes, and 1,948 scheduled training visits.

```sh
python -m coview_verl.data \
  --train /path/to/train.jsonl --val /path/to/val.jsonl --test /path/to/test.jsonl \
  --schedule-config ../coview-method.json --output "$COVIEW_DATA_BUNDLE"
```

With the bundle and services in place, run the one-step stage in the foreground.

```sh
CUDA_VISIBLE_DEVICES=0 coview-verl-train --config "$COVIEW_RUN/verl-config.yaml"
```

For a full campaign, compose a fresh configuration in a different output directory and omit `--max-steps`. Use `coview-verl-launch --config PATH/verl-config.yaml --log PATH/launch.log` to start the detached process on GPU 0. Its first two updates exercise a save and restore across worker processes. The trainer and optimizer step limits must match the visit schedule. The supplied profile uses two questions per update for 974 updates.

## Checkpoints and paired evaluation

Before each rollout and checkpoint, the trainer checks available disk space (`min_free_disk_gib`, default 20). It keeps the first two steps and the most recent five steps of full rollout artifacts by default (`rollout_keep_steps`). Earlier checkpointed steps retain their trajectory records after bulky artifacts are retired.

New checkpoints include a `SHA256SUMS` manifest. The trainer records its digest when a save completes and verifies payloads on restore. Keep the run’s training event log and checkpoint files together when moving a run. [Checkpoint integrity](../src/coview_verl/checkpoint_integrity.py)

Periodic validation uses the restored global step. At a scheduled validation step, the trainer uses the saved report for the matching checkpoint and manifest, or evaluates those weights if the report is missing.

After the final step, the campaign evaluates the base and trained policies and writes `evaluations/paired-val.json` and `evaluations/paired-test.json`. To compare two completed reports, pass them in base-then-trained order. Both reports must cover the same manifest and episode IDs.

```sh
python -m coview_verl.evaluation /path/to/base-report.json /path/to/trained-report.json
```
