# How CoView answers a question

A CoView episode contains a multiple-choice question, a local image and a set of candidate collaborator views. The policy must decide what it needs before it can see any collaborator pixels.

## From question to answer

1. **Plan.** The policy sees the question and a labelled 4 × 4 grid of local image tiles. It selects a connected set of tiles and can name a collaborator, describe the missing information and specify a communication budget. Choosing `NONE` gives a local-only answer with zero communication cost.
2. **Retrieve.** For a remote request, a separate vLLM selector locates evidence in the chosen collaborator view. CoView extracts the corresponding pixels under the requested budget. The selected local tiles retain their relative positions in one image.
3. **Answer.** The same policy receives the question and assembled evidence in a fresh conversation. It generates an answer and selects an option. Gold answers and human annotations about whether collaboration is necessary are available to the training code only.
4. **Assign credit.** For eligible trajectories, the scorer measures how the probability of the selected option changes under evidence replacement. The reward combines answer correctness, collaboration credit, transmitted area and format violations. The actor replays the recorded actions with the same constraints before the optimizer step.

The dataset adapter constructs the planner inputs, and the rollout engine implements both the local-only and remote paths. [Dataset adapter](../src/coview_verl/data.py) · [Rollout engine](../src/api_pipeline/multi_rollout.py) · [Evidence selector](../src/api_pipeline/selector.py)

## Collaboration credit

The default planner credit uses three replacement conditions. `signed_linear_max` subtracts the largest replacement probability from the original probability of the selected answer. The method profile names this rule `signed_linear`. The `signed_linear_mean` and `signed_linear_min` settings use the mean and smallest replacement probabilities, respectively. An optional `no_remote` setting compares the original evidence with the same local crop alone.

In the supplied profile, collaboration credit applies when the question is labelled as requiring collaboration and the answer is correct. Where a partner label is available, a positive bonus also requires the requested partner to match. The communication term scales with the fraction of the remote image transmitted. [Reward definitions](../src/collab_vlm/research_plan/protocol.py) · [Method configuration](../configs/phase2_v011_full1200_collab2.json)

## Training and evaluation

The CoView worker uses verl’s resident policy model and vLLM engine for generation. The example profile samples four trajectories per question and uses separate task and collaboration advantage channels. The actor checks action constraints and accounts for the difference between rollout and actor probabilities when computing updates. [Worker](../src/coview_verl/worker.py) · [Actor](../src/coview_verl/actor.py) · [Advantages](../src/coview_verl/advantages.py)

A full campaign compares the base policy and trained checkpoint on matching validation and test episodes. The paired reports count which questions each model alone answered correctly and report the accuracy difference with a paired 95% interval and exact McNemar test. [Evaluation code](../src/coview_verl/evaluation.py) · [Runtime guide](runtime.md)
