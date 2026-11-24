# Synthetic method fixture

`method.json` is a representative configuration for CPU mapping tests. It is not
a recovered training configuration, training dataset, or evidence of a real run.

Its shape and numeric settings were derived from the older saved file
`runs/codex-supervision/fresh-training-20261103/source/configs/phase2_v011_full1200_collab2.json`.
The recovered tests require the later `local_vllm` selector with served name
`qwen32b` and zero local prices, so those fields are explicit fixture adaptations.
The endpoint is loopback and these tests never issue a selector request.

All model, dataset, output and ledger paths are synthetic placeholders. The
schedule is 1,200 synthetic question IDs followed by the first 748 IDs repeated
(1,948 visits); it intentionally contains no actual dataset identifiers. Tests
create any writable artifacts in temporary directories. Reward, sampling,
optimizer and method assertions remain those of the recovered tests. This file
is not a training launcher input.
