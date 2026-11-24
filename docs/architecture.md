# Architecture

CoView combines a trainable visual policy with a separately served evidence selector. The policy operates on local and requested collaborator evidence. The verl adapter connects this method to upstream model, optimizer, rollout-engine, and checkpoint machinery. This guide describes the source recovered from the readable server on 24 November 2026; earlier R6 snapshots remain on the recovery branches.

## Module boundaries

| Module | Responsibility |
| --- | --- |
| `collab_vlm.research_plan.protocol` and related data helpers | Canonical episodes, collaboration contracts, reward definitions, and evidence metadata |
| `api_pipeline` | Prompt construction, action constraints, evidence selection, multi-view rollout, scoring, and trace records |
| `coview_verl.data` and `schedule` | Dataset validation, private trajectory metadata, and explicit training visits |
| `coview_verl.worker` and `backend` | CoView trajectories using verl's resident actor and vLLM engine |
| `coview_verl.actor`, `reward`, and `advantages` | Replay validation, reward handoff, and method-specific advantage computation |
| `coview_verl.runtime` and `lora_checkpoint` | Compatibility scopes for the recovered worker and LoRA checkpoint path |
| `coview_verl.main`, `campaign`, and `launch` | A training stage, staged training/evaluation, and detached process launch |
| `coview_verl.provenance`, `audit`, `resume`, and `checkpoint_retention` | Run snapshots, evidence checks, completion-based restore, and retention |

`api_pipeline.run` is a library of parsing and region-selection helpers, despite its filename. Supported command entry points are described in [runtime reconstruction](runtime-reconstruction.md).

## Training data flow

```mermaid
flowchart TD
    A[Canonical episodes and explicit visit schedule] --> B[Planner prompt with labelled local image]
    B --> C[Constrained policy rollout]
    C --> D[Evidence selector and collaborator pixels]
    D --> E[Answer and counterfactual scoring]
    E --> F[Reward and advantage channels]
    F --> G[Actor replay and upstream optimizer update]
    G --> H[Checkpoint and provenance receipts]
```

The diagram describes the full evidence path; individual trajectories may terminate or skip a scoring operation according to the existing protocol.

`CoViewDataset` keeps gold answers, necessity labels, and canonical records in private trajectory metadata. The model-facing planner input contains the prompt and local image. Dataset helpers validate explicit split labels and visit schedules rather than infer missing labels.

`CoViewWorker.generate_sequences` orchestrates episode rollouts. `CoViewBackend` uses the model and inference engine owned by the upstream worker; it does not construct a second training model or optimizer. Evidence selection uses the `local_vllm` transport through `api_pipeline.selector.EvidenceClient`. The configured selector model is separate from the policy model.

The actor replay path validates trajectory packets and applies the recorded action constraints. The recovered fused anchor obtains pre-update log probabilities from the update forward and applies the configured importance correction. Zero-signal batches have an explicit path that skips an optimizer update. These are method semantics; changes require research review and targeted validation.

## Persistence and external boundaries

The launcher starts a campaign, the campaign starts training stages, and each stage records its configuration and provenance. Resume selection uses completion receipts rather than trusting a checkpoint directory's name. The provenance guard compares the method, inputs, visit schedule, and training protocol across launches. It separately records the declared multimodal processor-cache capacity, which may change during a resume.

Validation writes the aggregate report, a local/collaboration split, and an appended validation curve. These reports describe observed trajectories and collaborator choices; they do not alter the training reward. Trace files support audits of trajectories, actor versions, and optimizer activity.

`patches/verl-v0.6.1/verl/` holds four recovered upstream overlays and a version marker. The complete upstream framework and its neighboring configuration files remain external; this patch directory is deliberately outside the import path. `configs/` contains the historical method JSON. Separately archived current/next server profiles in `recovery-materials/server-2026-11-24/` retain their original paths and assumptions and are not interchangeable launch recipes.

The [CPU regression suite](../CONTRIBUTING.md#test-scope) covers local contracts and test doubles around these boundaries. The restored original environment fails with an `invalid ELF header`, and independent CPU installation and regression checks passed on macOS and Linux. Actual GPU execution, selector behavior, and checkpoint restoration need independent validation. See [runtime reconstruction](runtime-reconstruction.md) and [RECOVERY.md](../RECOVERY.md).

## Collaboration credit

`reward.contrast_metric` accepts `signed_linear_max` (historical alias `signed_linear`), `signed_linear_mean`, and `signed_linear_min`. These subtract the strongest, average, or weakest replacement probability from the original probability of the same selected answer.

The default `reward.planner_credit` is `replacement`. In the official trainer, opt-in `no_remote` uses the original probability minus the probability with only the same merged local crop. The scorer uses the same target label and the answer generated for each condition. The local-only condition takes one additional answer generation and option-scoring pass on eligible trajectories, with no selector request. It replaces the planner's contrast term and leaves the replacement measurements available for comparison. The existing gates, signed partner rule, and answer-action credit still apply.

For the recovered `expV-l32-full270` run, steps 1–110 contain 13,696 readable official trajectory records out of 14,080 scheduled. Steps 63–65 lack usable records. The logged collaboration component was positive in 516 rows (3.77%), negative in 858, and zero in 12,322. Four-condition probabilities survived for 457 measured trajectories out of 1,920 rows in steps 96–110. Holding the outputs fixed, max yields 205 positive contrasts (44.86%), mean 396 (86.65%), and min 433 (94.75%). The 457 max values reproduce the logged contrast. These are paired offline sign counts. Determining which rule improves accuracy requires training and matched evaluation.
