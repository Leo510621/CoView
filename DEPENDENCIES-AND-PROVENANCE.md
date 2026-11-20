# Recovered dependencies and supplementary source

The repository root preserves the recovered R6 source. These supplements preserve earlier packaging and dataset builders; they do not change the recovered training implementation.

## Official verl dependency

The local official checkout and the saved migration receipt identify **verl v0.6.1**: https://github.com/verl-project/verl/tree/v0.6.1 . Its Apache-2.0 license and notice are preserved in `third_party/verl-v0.6.1/`.

The recovered root `verl/` is a four-file overlay, not the complete framework:

- `verl/utils/dataset/rl_dataset.py`
- `verl/trainer/main_ppo.py`
- `verl/trainer/ppo/ray_trainer.py`
- `verl/trainer/config/ppo_trainer.yaml`

Runtime reconstruction requires the complete official release plus these recovered overlay files. Their later R6 compatibility with an unmodified v0.6.1 installation has not been validated by this recovery. The saved tag documents the original migration dependency, not a new successful installation.

## Historical project packaging

`recovery-materials/2026-11-09/pyproject.toml` is copied unchanged from the November 9 source snapshot. Its GPU dependency pins precede the recovered R6 code. It is archival packaging, not a verified installation specification for R6; its README reference belongs to that original project layout.

## Dataset builder closure

`recovery-materials/data-builders/` retains the original sibling directory names so the builders' relative imports remain meaningful:

- `data-v3-20261109/builder/`: all recovered Python scripts from this builder directory.
- `data-multiview-20261109/builder/`: `build_v2.py`, `verify_v2.py`, and `route_diagnostics.py`, which the v3 builder imports.
- `data-rebuild-20261109/geometry.py`: geometry helpers imported by the v2 and v3 builders.

These scripts use NumPy, SciPy (including `scipy.optimize.milp`), and Pillow. They require original images, v1 split assignments, v2 release manifests and evidence annotations, and related supplementary inputs. Those data are not included in this code-only recovery. Some scripts retain original machine paths and deployment commands; no dataset rebuild or deployment was executed while assembling this archive.

The supplementary files were copied from local saved records on 2026-11-20. No source logic or runtime configuration was changed. Original server Git history and a verified complete R6 environment remain unavailable.
