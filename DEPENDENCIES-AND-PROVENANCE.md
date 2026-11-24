# Dependencies and recovered source

The current `src/`, historical `configs/` JSON, tests, and server tools come from the source read on the restored server on 24 November 2026. Earlier R6 source remains inspectable on `recovery/2026-11-13`; `recovery/2026-11-24` preserves the newer snapshot before engineering changes. Source readability does not establish runtime health: the original training environment fails with an `invalid ELF header`, and independent CPU installation and regression checks passed on macOS and Linux.

## Official verl dependency

The saved migration evidence and recovered version marker identify [verl v0.6.1](https://github.com/verl-project/verl/tree/v0.6.1). Its Apache-2.0 license and notice are preserved in `third_party/verl-v0.6.1/`.

`patches/verl-v0.6.1/verl/` contains four recovered upstream overlays:

- `utils/dataset/rl_dataset.py`
- `trainer/main_ppo.py`
- `trainer/ppo/ray_trainer.py`
- `trainer/config/ppo_trainer.yaml`

The adjacent `version/version` records `0.6.1`. This partial tree is outside the package import path. Runtime reconstruction requires a complete upstream checkout with these four files applied, its dependency/configuration closure, and recorded upstream revision and overlay diff. [Runtime reconstruction](docs/runtime-reconstruction.md) gives concrete preparation and offline composition commands. No newly validated complete GPU installation is asserted.

## Packaging and configuration evidence

The root `pyproject.toml` defines the maintained package and CPU development extras. `requirements-gpu.txt` retains server target versions, including vLLM 0.11.0; it does not lock every upstream dependency or identify compatible native-extension builds. `recovery-materials/2026-11-09/pyproject.toml` preserves older packaging unchanged and predates R6.

`configs/phase2_v011_full1200_collab2.json` was recovered from the readable server and retains its historical method settings and machine paths. `recovery-materials/server-2026-11-24/` separately retains the server's `method-config.json`, `method-config-next.json`, and `profiles-next-run.json`. These describe different method/batching choices and schedule references; filenames do not establish which settings were successfully executed. Preserve the originals and adapt reviewed copies for a new machine.

The server snapshot adds stratified validation reports and disables the vLLM multimodal processor cache. Launch provenance records that declared cache setting separately from the training protocol. Other source differences include removed unused legacy helpers; superseded first-party source is retained under `recovery-materials/legacy-src/` where applicable. These differences remain inspectable against the recovery branches.

## Dataset builder closure

`recovery-materials/data-builders/` retains sibling directory names needed by the original relative imports:

- `data-v3-20261109/builder/`: recovered Python builder scripts.
- `data-multiview-20261109/builder/`: `build_v2.py`, `verify_v2.py`, and `route_diagnostics.py`, imported by the v3 builder.
- `data-rebuild-20261109/geometry.py`: shared geometry helpers.

The builders use NumPy, SciPy (including `scipy.optimize.milp`), and Pillow. They also require original images, split assignments, release manifests, evidence annotations, and supplementary inputs excluded from this code repository. Historical scripts retain machine paths and deployment commands. Reading and archiving them does not establish a successful dataset rebuild or experiment reproduction.
