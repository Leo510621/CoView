# Contributing

Use a focused branch and a reviewable pull request. Explain the problem, the resulting behavior, the validation performed, and any remaining uncertainty. Keep unrelated cleanup separate from changes to research behavior.

## Development environment

From the repository root, use Python 3.10 or newer:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
pytest -q
ruff check src tests
ruff format --check src tests
python -m build
```

`.[test]` installs the CPU test dependencies without the lint and build tools. Neither extra reconstructs the GPU stack. The current dependency declarations are an engineering baseline, not the recovered machine's lockfile. Dependency installation may access package registries; the ordinary regression suite should use local synthetic inputs and temporary directories.

## Test scope

The default suite checks protocol validation, evidence ownership, rewards and advantages, rollout orchestration, checkpoint boundaries, and provenance using CPU computations and test doubles. These checks do not load production model weights or establish GPU training equivalence.

Optional integration checks are marked `integration` and skipped unless `--run-integration` is supplied. Depending on the test, their prerequisites include a complete compatible verl installation, local tokenizer/model files, the original dataset bundle, or additional runtime packages. Inspect collected tests and skip reasons before interpreting a result:

```sh
pytest --collect-only -q
pytest -q -rs
pytest -q --run-integration -m integration -rs
```

Configure the relevant artifact directories before opting in:

| Variable | Expected directory |
| --- | --- |
| `COVIEW_VERL_SOURCE` | Complete upstream checkout containing `verl/__init__.py`, workers, and trainer configuration |
| `COVIEW_MODEL_PATH` | Local policy model directory containing tokenizer files |
| `COVIEW_DATA_BUNDLE` | Dataset bundle containing `train.jsonl` and `train-schedule.json` |

Explicitly requested integration checks fail when their declared prerequisites are unavailable. Select a test file or node when validating only one external dependency. The ordinary configuration tests use a documented [synthetic method fixture](tests/fixtures/README.md), which is not a recovered experiment configuration.

A skipped test is unverified coverage. Record the command, Python and dependency versions, pass/fail/skip counts, and unavailable prerequisites when reporting validation. Do not create substitute research inputs merely to make an integration check pass. [Runtime reconstruction](docs/runtime-reconstruction.md) describes the external dependencies.

## Changes and review

- Keep the `recovery/*` branches intact. Add engineering changes to a development branch so the recovered snapshots remain inspectable.
- Preserve prompt text, reward formulas, constrained decoding, sample schedules, and checkpoint semantics during maintenance. If a research change is intended, state it explicitly and provide appropriate evidence.
- Use the repository's Ruff configuration for style. Prefer clear module boundaries and existing helpers over additional frameworks.
- Add regression coverage for a behavioral fix at the boundary that failed. Do not weaken assertions, hide unexpected errors, or relabel failed tests as optional to obtain a green run.
- Keep datasets, weights, run outputs, credentials, and personal machine configuration out of commits. Check staged changes; ignore rules are only one safeguard.
- Preserve upstream copyright and license notices. Identify the origin and license of added third-party material.

For changes affecting the research method, review the relevant protocol and algorithm code as well as test results. For runtime changes, document which actual framework, model, and hardware combination was exercised. A successful CPU check is not evidence of a successful distributed or GPU run.

## Guidance

These sources inform this project's local practices; they do not certify the repository:

- [Oxford RSE's Research Software Engineering Policy Template](https://www.rse.ox.ac.uk/sites/g/files/vzsiac2926/files/rse/documents/media/guidelines_for_rse_policy.pdf) is a departmental policy template covering version control, documentation, testing, preservation, and licensing.
- [Google's Standard of Code Review](https://google.github.io/eng-practices/review/reviewer/standard.html) favors changes that improve code health and decisions grounded in technical evidence.
- [Cambridge's Part II project guidance](https://www.cst.cam.ac.uk/teaching/part-ii/projects/running-the-project) is student-project guidance, including iterative development and testing. It is not a university-wide research software certification standard.

Training launches require an editable checkout (`pip install -e .`) for source provenance. Wheel installations support library and packaging use; see the runtime guide.
