"""Exercise the config CLI's publication boundary without starting verl."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from threading import Barrier

from omegaconf import OmegaConf
from omegaconf.errors import InterpolationKeyError
import pytest

from coview_verl import config


def cli_args(method, output):
    return [
        "--method-config",
        str(method),
        "--bundle-dir",
        str(output.parent / "bundle"),
        "--output-root",
        str(output),
    ]


def write_input(tmp_path, name):
    fixture = json.loads((Path(__file__).parent / "fixtures/method.json").read_text())
    fixture["model"] = name
    path = tmp_path / name
    path.write_text(json.dumps(fixture))
    return path


def test_invalid_yaml_leaves_output_retryable(tmp_path, monkeypatch):
    method = write_input(tmp_path, "first")
    root = tmp_path / "run"
    args = cli_args(method, root)
    invalid = OmegaConf.create({"trainer": {"total_training_steps": "${undefined}"}})
    monkeypatch.setattr(config, "build_config", lambda **_: invalid)
    with pytest.raises(InterpolationKeyError):
        config.main(args)
    assert not (root / "verl-config.yaml").exists()
    assert not (root / "method-config.json").exists()

    valid = OmegaConf.create({"trainer": {"total_training_steps": 1}})
    monkeypatch.setattr(config, "build_config", lambda **_: valid)
    config.main(args)
    assert OmegaConf.load(root / "verl-config.yaml").trainer.total_training_steps == 1


def test_competing_config_commands_publish_one_matching_pair(tmp_path, monkeypatch):
    root = tmp_path / "run"
    inputs = [write_input(tmp_path, name) for name in ("first", "second")]
    barrier = Barrier(2, timeout=10)

    def compose(method_config, **_):
        model = config._read_method(method_config)["model"]
        barrier.wait()
        return OmegaConf.create({"model": model, "trainer": {"total_training_steps": 1}})

    monkeypatch.setattr(config, "build_config", compose)
    with ThreadPoolExecutor(max_workers=2) as pool:
        writers = [pool.submit(config.main, cli_args(method, root)) for method in inputs]
        errors = [writer.exception() for writer in writers]

    assert sum(error is None for error in errors) == 1
    assert sum(isinstance(error, FileExistsError) for error in errors) == 1
    winner = inputs[errors.index(None)].name
    assert json.loads((root / "method-config.json").read_text())["model"] == winner
    assert OmegaConf.load(root / "verl-config.yaml").model == winner


def test_existing_yaml_created_during_composition_is_preserved(tmp_path, monkeypatch):
    method = write_input(tmp_path, "first")
    root = tmp_path / "run"
    root.mkdir()
    yaml = root / "verl-config.yaml"

    def compose(**_):
        yaml.write_text("existing: true\n")
        return OmegaConf.create({"trainer": {"total_training_steps": 1}})

    monkeypatch.setattr(config, "build_config", compose)
    with pytest.raises(FileExistsError):
        config.main(cli_args(method, root))
    assert yaml.read_text() == "existing: true\n"
    assert list(root.iterdir()) == [yaml]


def test_both_configs_use_the_same_input_snapshot(tmp_path, monkeypatch):
    method = write_input(tmp_path, "original")
    root = tmp_path / "run"

    def compose(method_config, **_):
        original = config._read_method(method_config)["model"]
        revised = json.loads(method.read_text())
        revised["model"] = "revised-while-composing"
        method.write_text(json.dumps(revised))
        return OmegaConf.create({"model": original, "trainer": {"total_training_steps": 1}})

    monkeypatch.setattr(config, "build_config", compose)
    config.main(cli_args(method, root))
    assert json.loads((root / "method-config.json").read_text())["model"] == "original"
    assert OmegaConf.load(root / "verl-config.yaml").model == "original"
