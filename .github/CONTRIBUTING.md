# Contributing to CoView

Install the development dependencies from the repository root and run the same checks as CI.

```sh
python -m pip install -e '.[dev]'
python -m pip check
make check
make build
```

For a bug fix, add a regression at the failing entry point. For a change to prompts, evidence selection, rewards or sampling, describe its effect on the experiment. Report the tests and runtime used. Integration checks require external inputs. [Test prerequisites](../tests/README.md) · [Runtime guide](../docs/runtime.md)

Keep private data, weights, credentials and run artifacts outside Git. Preserve upstream notices when modifying third-party code.
