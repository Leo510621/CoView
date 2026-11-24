# Running the tests

Run the portable CPU suite with `python -m pytest` after installing `.[test]`.
The default run explicitly skips tests marked `integration`; it does not load
the model tokenizer, training framework, FlashAttention or the full data bundle.
The [CPU fixture](fixtures/method.json) uses synthetic paths and question IDs, a
loopback selector named `qwen32b`, and zero selector charges. Its schedule lists
1,200 questions followed by a second visit to the first 748. Tests write to temporary
directories. For training, use the [method configuration](../configs/phase2_v011_full1200_collab2.json)
with the corresponding dataset.

Integration tests preserve the original method assertions. Enable only the
needed subset, for example:

```sh
COVIEW_VERL_SOURCE=/path/to/complete/pinned/verl \
  python -m pytest --run-integration tests/test_verl_config.py

COVIEW_MODEL_PATH=/path/to/Qwen2.5-VL-7B-Instruct \
  python -m pytest --run-integration tests/test_coview_v013_profile.py -k GrammarV7
```

`COVIEW_VERL_SOURCE` must point to the complete upstream checkout matching the
training environment. CoView's [verl overlays](../patches/verl-v0.6.1/) apply to that checkout.
Install its runtime dependencies in the integration environment. `COVIEW_MODEL_PATH`
must contain the original local tokenizer; these tests never download model files.
The mask tests additionally require Transformers and xgrammar. The vision hook
test requires an importable FlashAttention installation.

The full published schedule test additionally reads `COVIEW_DATA_BUNDLE`, whose
directory must contain the original `train.jsonl` and `train-schedule.json`.
These artifacts are not replaced by the synthetic CPU fixture. Missing or broken
prerequisites fail visibly when `--run-integration` is requested. Selecting `-m
integration` alone does not bypass the opt-in flag. CPU results do not certify
GPU numerics or full training.
