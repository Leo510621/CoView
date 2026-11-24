# CoView Engineering Baseline Implementation Plan

> **For agentic workers:** Use executing-plans for implementation with independent final review.

**Goal:** Make the recovered project installable, testable and maintainable before private GitHub upload.

**Architecture:** Retain the three existing source packages and the archived upstream overlay. Add conventional package metadata, explicit test fixtures, offline checks and documentation; fix reproducible engineering defects without altering research algorithms.

**Tech Stack:** Python, setuptools, pytest, Ruff, GitHub Actions; optional PyTorch/verl/vLLM GPU integration.

**Spec:** docs/engineering-spec.md

## Global Constraints

- Preserve original recovery branches and all existing reward/prompt/sampling behavior.
- No GPU training, API calls, secret upload or new blanket software license.
- Report optional/integration checks as skipped unless actually executed.

## Review Focus

- Installing from a wheel must expose all three project packages and CLI entrypoints.
- A missing upstream framework must not be mistaken for the partial verl overlay.
- CPU test fixtures must not silently substitute synthetic inputs for measured training evidence.
- Tests must not use parent checkout source or require original machine paths.
- Recovery material and third-party source must retain provenance and licensing.

## Tasks

### Task 1: Package and isolate the test suite

- [x] Reproduce missing packaging and wrong-source import failures.
- [x] Add pyproject.toml, build manifest, development dependencies and explicit test configuration.
- [x] Restore a synthetic method fixture for pure mapping tests; label it as a fixture.
- [x] Make model/framework integrations explicit and fail requested-but-missing prerequisites.
- [x] Verify fresh installation, wheel content, CLI help and CPU tests.

### Task 2: Engineering quality checks and minimal fixes

- [x] Run linter and existing regression tests; trace concrete failures.
- [x] Add regression tests before functional fixes; leave method decisions unchanged.
- [x] Apply consistent formatting and compare source ASTs to isolate functional changes.
- [x] Add CI matching local checks, with read-only permissions and no external model calls.

### Task 3: Document, review and publish

- [x] Document architecture, development, runtime reconstruction and contribution/security policy.
- [x] Independent whole-diff review; resolve material findings and rerun affected checks.
- [x] Commit and push main plus original recovery branches to private Leo510621/CoView.
- [x] Verify remote visibility, file tree and hosted CI; report remaining GPU limitations.

## Execution record

Pre-flight: packaging provides the import roots used by tests and CI; documentation uses the same commands. No research interface changes.
Ruling: execute the user's already-authorized maintenance and upload without a separate plan-approval stop.

24 November update: actual server source imported and preserved in recovery/2026-11-24. Both isolated macOS and Linux CPU suites pass311 with23 explicit integration skips;2 real upstream configuration checks pass. Original GPU runtime is damaged before application import; no GPU training claim. Backend startup exception regression was observed failing before the fix and passing afterward.

Final review: fixed engine cleanup double-failure hang and wheel-source provenance guard; both regression tests RED→GREEN. Final macOS and Linux suites313 passed/23skipped; real upstream config2passed and local tokenizer grammar3passed. Minor documentation and sdist marker findings fixed. Ruling: full GPU execution and checkpoint resumption remain unverified because restored native training environment is corrupt; no training launch authorized as part of packaging maintenance.

Publication: private main and recovery branches uploaded. GitHub Quality run https://github.com/Leo510621/CoView/actions/runs/45368117596 passed on Python3.10 and3.12, including clean installation, lint, format, tests, build and wheel installation outside checkout.
