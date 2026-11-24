![CoView. Two drone views of Innsbruck show city blocks beneath the Alps. Gold brackets mark the same building in both frames.](docs/assets/coview-cover.webp)

# Multi-UAV visual question answering

CoView trains a model to answer questions from one UAV’s view and request visual evidence from another when needed.

## Start here

For Python 3.10 or newer, from the repository root, create a fresh environment. Choose another unused path if the example directory already exists:

```sh
python3 -m venv ../coview-cpu-env
source ../coview-cpu-env/bin/activate
python -m pip install -e '.[dev]'
python -m pip check
pytest -q
ruff check src tests
ruff format --check src tests
```

These commands install development dependencies from package registries. For a prepared wheelhouse and configuration composition without network access, follow [runtime reconstruction](docs/runtime-reconstruction.md). Integration tests require explicitly supplied framework, model, or dataset artifacts; inspect skip reasons with `pytest -q -rs`. See [Contributing](CONTRIBUTING.md) for test scope. CPU checks do not establish experiment reproduction.

## Repository map

| Location | Purpose |
| --- | --- |
| `src/collab_vlm/` | Episode and collaboration protocols, evidence geometry, inference and scoring helpers |
| `src/api_pipeline/` | Core inference and rollout engine for both local and hosted selectors. The historical import name is retained for existing runs. |
| `src/coview_verl/` | verl integration, rewards and advantages, actor replay, checkpoints, and campaign orchestration |
| `tests/` | Regression tests and optional integration checks |
| `patches/verl-v0.6.1/verl/` | Four recovered upstream overlays and a version marker; apply to a complete external verl checkout |
| `configs/` | Historical method configuration recovered from the server |
| `expV-l32-full270/`, `expV-l32-gate/` | Historical experiment configurations with original machine paths |
| `recovery-materials/` | Historical packaging/builders, superseded source, and separately archived server method profiles |
| `third_party/verl-v0.6.1/` | Preserved upstream license and notice |

Read the [architecture guide](docs/architecture.md) for module boundaries and the [runtime reconstruction guide](docs/runtime-reconstruction.md) before running a dataset or training command. Operational reports belong in the private repository; see [Security](SECURITY.md) for sensitive reports and material that must stay out of Git.

## Recovery history

The source was recovered from the restored server on 24 November 2026. Independent CPU installation and regression checks passed on macOS and Linux. The original training environment fails with an `invalid ELF header`; GPU training and checkpoint resumption still require verification. See the [verification record](docs/verification-2026-11-24.md) for the exact checks and results.

The `recovery/2026-11-09` and `recovery/2026-11-13` branches preserve the earlier recovery copies, including R6. `recovery/2026-11-24` preserves the newly readable server source before engineering changes. These snapshot commits record recovered contents; they do not reconstruct the original server's Git chronology.

Datasets and original images, model weights, API credentials, and training checkpoints are excluded. A separately retained `global_step_115` checkpoint was located during recovery; its resumption has not been tested. [RECOVERY.md](RECOVERY.md) records the sources, and [DEPENDENCIES-AND-PROVENANCE.md](DEPENDENCIES-AND-PROVENANCE.md) explains the upstream dependency and archival supplements.

## Licensing and engineering guidance

No new license is assigned to first-party CoView code by this recovery. The upstream [verl license](third_party/verl-v0.6.1/LICENSE) and [notice](third_party/verl-v0.6.1/Notice.txt) remain applicable to their respective material. Repository access does not replace a licensing decision by the rights holders.

The engineering practices are informed by the guidance linked in [Contributing](CONTRIBUTING.md#guidance). This repository does not claim certification, endorsement, or audited compliance from Oxford, Cambridge, or Google.

Cover photography by TheTokl. The cover uses two cropped frames (00:14 and 00:08) from the same drone flight, with a title and framing marks added. The adapted cover is licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). [Original footage](https://commons.wikimedia.org/wiki/File:Innsbruck_panoramic_by_TheTokl.webm)
