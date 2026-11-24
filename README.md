![CoView — a camera drone above Innsbruck with the snow-covered Alps in the background.](docs/assets/coview-cover.webp)

# Learning to Collaborate from Multi-view Degraded Observations

CoView trains a model to answer visual questions using local evidence and to request a crop from another UAV when needed.

[Method](docs/architecture.md) · [GPU training and evaluation](docs/runtime.md) · [Configuration](configs/phase2_v011_full1200_collab2.json)

## Run the CPU tests

In a Python 3.10+ environment, run these commands from the repository root.

```sh
python -m pip install -e '.[test]'
python -m pytest -q
```

CoView has no declared first-party license. The verl patches retain their upstream terms. [Apache 2.0](patches/verl-v0.6.1/LICENSE) · [Notice](patches/verl-v0.6.1/Notice.txt)

Cover adapted from TheTokl’s *Innsbruck panoramic*, with an AI-generated drone and lettering. [Original footage](https://commons.wikimedia.org/wiki/File:Innsbruck_panoramic_by_TheTokl.webm) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
