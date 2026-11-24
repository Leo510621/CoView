# Verification record — 24 November 2026

## Source and scope

The maintained source was compared with the readable server at `coview/implementation/source`. The untouched server snapshot is preserved as `recovery/2026-11-24`; earlier recovery branches remain intact. Historical server metadata and method profiles are labelled under `recovery-materials/server-2026-11-24/`.

Engineering work adds packaging, development dependencies, portable tests, formatting, CI and documentation. The four upstream modifications now live under `patches/verl-v0.6.1/` rather than an importable partial framework directory. Runtime cleanup on the server predates this work. No reward, prompt, sampling or optimizer algorithm was redesigned during this maintenance.

The functional fixes move asynchronous engine dependency initialization inside the existing error handler and settle callers before engine-abort cleanup. Both startup and double-failure cases now deliver the original error. Training provenance also refuses wheel layout before writing records, so it cannot record an unrelated source identity. Without it, a missing engine dependency left generation callers pending. The new regression failed with a timeout before the fix and passed afterward. Existing scheduling tests use an explicit fake engine for CPU coverage; they do not certify vLLM CUDA execution.

## Executed checks

| Check | Actual result |
| --- | --- |
| Fresh macOS development environment, Python 3.13.5, Torch 2.8.0 | 313 passed, 23 optional integrations skipped |
| Independent server directory, Linux, Python 3.11.5, Torch 2.8.0+cpu | 313 passed, 23 optional integrations skipped |
| Actual complete server verl v0.6.1 configuration | 2 integration checks passed: YAML composition and constructor-key collision check |
| Real local policy tokenizer and xgrammar 0.1.25, CPU | 3 integration checks passed: supported grammar versions, mask equality and cache reuse |
| Ruff E4/E7/E9/F and formatting | Passed; 103 maintained Python files |
| Formatter equivalence | Initial formatting changed no Python ASTs |
| Distribution build | Wheel and source distribution built successfully |
| Wheel source inventory | All 65 maintained Python source modules included; no partial upstream framework packaged |
| Fresh wheel installation outside the checkout | All three project packages imported from installed site-packages |
| Configuration and launch CLI help | Both executed successfully without starting a process |
| Credential-pattern screening | No credential-shaped values found in the upload file set |

Direct development tools are fixed in `pyproject.toml`. These checks cover CPU regression and packaging. Optional checks remain visible through pytest skip reasons and require explicit `--run-integration` plus the documented artifacts.

## Runtime limitation

The restored original GPU environment currently fails while importing a standard-library extension with `invalid ELF header`. Other restored environments also have missing or invalid Torch binaries. This failure occurs before CoView training code runs. Verification therefore used a newly created, separate CPU environment and did not repair or overwrite those original environments.

The first policy safetensors shard has a parseable header; this is only a file-header check. Full model tensors, complete GPU generation, a selector service, checkpoint restoration and a full optimizer training step were not validated in this maintenance. No training or accuracy comparison was started. Rebuild the GPU environment and run the documented integrations before a training launch.

Final review: both material runtime findings were reproduced with failing tests and fixed. The upstream version marker and linked documentation are included in the source distribution. The existing remote cache-fix commit, validation report tool and launch record were preserved during publication.

Hosted verification: [GitHub Quality run](https://github.com/Leo510621/CoView/actions/runs/45368117596) passed on Python3.10 and3.12. Both jobs completed development installation, dependency checking, lint/format, CPU regression, distribution build and installed-wheel checks.
