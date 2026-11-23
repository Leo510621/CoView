# CoView

CoView multi-UAV collaborative visual learning: recovered source, training, evaluation and dataset tooling.

Reinforcement-learning training code for a Qwen2.5-VL-7B + LoRA policy that
collaborates with UAV teammates: the policy decides whether its local view is
sufficient, selects a collaborator, and files a targeted evidence request.

## Layout

| Path | Contents |
|---|---|
| `src/coview_verl/` | verl integration: worker, rollout, advantages, config, resume, provenance |
| `src/collab_vlm/` | contract protocol, evidence rendering, research plan |
| `src/api_pipeline/` | core rollout/scoring engine (naming predates the local-selector switch) |
| `tests/` | unit and integration tests |
| `verl/` | local patches applied to verl |
| `expV-l32-*/` | run configurations |

## Training

- Policy: Qwen2.5-VL-7B-Instruct + LoRA (r8, alpha16), FSDP, bf16
- Algorithm: GRPO with a fused pi_old anchor (one optimizer step per batch)
- Selector: local Qwen2.5-VL-32B-Instruct-AWQ served by vLLM
- Reward: `R = T + beta*C`, with `T` the answer term and `C` the collaboration term

## Status

Recovered from a snapshot of the training server, whose data disk failed on
2026-11-13. The newest changes (fused-anchor unification, dead-code removal,
stratified validation reporting) exist only as patches in the operator's notes
and are not all present here.
