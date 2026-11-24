![CoView — a camera drone above Innsbruck with the snow-covered Alps in the background.](docs/assets/coview-cover.webp)

# CoView · Multi-UAV visual question answering

When should one UAV ask another for a second view? CoView trains a vision–language model to answer multiple-choice questions under a communication budget. The model selects tiles from its own image and can request a region from another UAV. It then answers from the selected pixels. During training, CoView measures how the answer probability changes when those pixels are replaced.

## Try the scoring rule

From the repository root, create a Python 3.11 environment and install CoView.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

This CPU example scores the same answer under four evidence conditions using illustrative probabilities.

```python
from collab_vlm.research_plan.protocol import collaboration_contrast

controls = {"replace_local": 0.45, "replace_cross_case": 0.55, "replace_same_case": 0.60}
score = collaboration_contrast(0.80, controls, metric="signed_linear_max")
print(f"{score['value']:.2f}")  # 0.20
```

The answer has probability 0.80 with the selected evidence and 0.60 under the strongest replacement. Their difference supplies the collaboration signal for eligible trajectories. [Architecture guide](docs/architecture.md)

## Run the tests or train a model

```sh
python -m pip install -e '.[dev]'
python -m pytest -q
```

The default suite exercises episode validation, evidence selection, rewards, replay and checkpoint handling on CPU. Framework and model integration tests take explicit local inputs. [Test prerequisites](tests/README.md)

The training pipeline uses a Qwen2.5-VL policy, a separately served vLLM evidence selector and a patched verl v0.6.1 checkout. Training also requires external model weights, episode manifests and source images. End-to-end GPU training and checkpoint resumption remain unverified for this checkout. [Runtime guide](docs/runtime.md) · [Method configuration](configs/phase2_v011_full1200_collab2.json)

## Code layout

| Package | Responsibility |
| --- | --- |
| [collab_vlm](src/collab_vlm/) | Episodes, visual evidence geometry, planner contracts and reward definitions |
| [api_pipeline](src/api_pipeline/) | Constrained generation, selector requests, evidence retrieval and answer scoring |
| [coview_verl](src/coview_verl/) | Dataset loading, policy updates, checkpoints and paired evaluation |

## Licensing and cover credit

The authors have not specified a license for the first-party CoView code. The verl-derived files retain their upstream terms. [Apache 2.0 license](third_party/verl-v0.6.1/LICENSE) · [Upstream notice](third_party/verl-v0.6.1/Notice.txt)

The cover uses the 00:14 frame from *Innsbruck panoramic* by TheTokl, cropped and color-graded, with an AI-generated foreground drone and project lettering. The cover is licensed under CC BY-SA 4.0. [Original footage](https://commons.wikimedia.org/wiki/File:Innsbruck_panoramic_by_TheTokl.webm) · [Cover license](https://creativecommons.org/licenses/by-sa/4.0/)
