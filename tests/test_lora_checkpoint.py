"""CPU-only checkpoint payload/restore checks; no model downloads or API calls."""

from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass
import io
import math
from types import SimpleNamespace
import unittest

from coview_verl.lora_checkpoint import (
    adapter_parameters,
    checkpoint_model_kind,
    filter_adapter_state,
    lora_model_checkpoint_scope,
    validate_adapter_state,
)

try:
    import torch
except ImportError:
    torch = None


@dataclass
class TensorFixture:
    shape: tuple = (2, 2)
    dtype: str = "float32"
    requires_grad: bool = True
    value: int = 0

    def numel(self):
        return math.prod(self.shape)

    def element_size(self):
        return 4


class ModelFixture:
    """An explicit tiny module fixture, not a simulated real FSDP validation."""

    def __init__(self):
        self.parameters = OrderedDict(
            [
                ("base.weight", TensorFixture(requires_grad=False, value=10)),
                ("block.lora_A.default.weight", TensorFixture(shape=(1, 2), value=1)),
                ("block.lora_B.default.weight", TensorFixture(shape=(2, 1), value=2)),
            ]
        )
        self.hooks = OrderedDict()
        self.load_strict = []

    def named_parameters(self):
        return [("_fsdp_wrapped_module." + k, v) for k, v in self.parameters.items()]

    def register_state_dict_post_hook(self, fn):
        index = max(self.hooks, default=-1) + 1
        self.hooks[index] = fn
        return SimpleNamespace(remove=lambda: self.hooks.pop(index))

    def state_dict(self):
        state = deepcopy(self.parameters)
        for hook in list(self.hooks.values()):
            self.assert_none(hook(self, state, "", {}))
        return state

    @staticmethod
    def assert_none(value):
        assert value is None

    def load_state_dict(self, state, strict=True, assign=False):
        self.load_strict.append(strict)
        missing = sorted(set(self.parameters) - set(state))
        extra = sorted(set(state) - set(self.parameters))
        if strict and (missing or extra):
            raise RuntimeError("strict full-state mismatch")
        for name in set(state) & set(self.parameters):
            self.parameters[name].value = state[name].value
        return SimpleNamespace(missing_keys=missing, unexpected_keys=extra)


class LoRACheckpointFixtureTest(unittest.TestCase):
    def test_save_hook_preserves_adapter_values_and_existing_hook_order(self):
        model = ModelFixture()
        events = []
        model.register_state_dict_post_hook(
            lambda m, state, p, md: events.append(("before", len(state)))
        )
        with lora_model_checkpoint_scope(
            model, mode="save", base_model_path="/fixed/original/base"
        ) as receipt:
            cpu_hook = model.register_state_dict_post_hook(
                lambda m, state, p, md: events.append(("after", len(state)))
            )
            saved = model.state_dict()
            cpu_hook.remove()
        self.assertEqual(events, [("before", 3), ("after", 2)])
        self.assertEqual(set(saved), set(adapter_parameters(model)))
        self.assertEqual(saved["block.lora_A.default.weight"].value, 1)
        self.assertEqual(model.parameters["base.weight"].value, 10)
        self.assertEqual(receipt["model_payload"], "lora_only")
        self.assertEqual(receipt["saved_model_bytes"], 16)
        self.assertTrue(receipt["instance_scope_restored"])
        self.assertEqual(set(model.state_dict()), set(model.parameters))

    def test_old_full_payload_remains_strict_and_new_adapter_payload_keeps_base(self):
        model = ModelFixture()
        full = model.state_dict()
        full["base.weight"].value = 11
        with lora_model_checkpoint_scope(
            model, mode="load", base_model_path="/fixed/original/base"
        ) as full_receipt:
            model.load_state_dict(full)
        self.assertEqual(full_receipt["model_payload"], "full")
        self.assertEqual(model.load_strict[-1], True)
        self.assertEqual(model.parameters["base.weight"].value, 11)
        lora = filter_adapter_state(model.state_dict(), adapter_parameters(model))
        lora["block.lora_A.default.weight"].value = 8
        with lora_model_checkpoint_scope(
            model, mode="load", base_model_path="/fixed/original/base"
        ) as receipt:
            result = model.load_state_dict(lora)
        self.assertEqual(model.load_strict[-1], False)
        self.assertEqual(result.missing_keys, ["base.weight"])
        self.assertEqual(model.parameters["base.weight"].value, 11)
        self.assertEqual(model.parameters["block.lora_A.default.weight"].value, 8)
        self.assertEqual(receipt["model_payload"], "lora_only")
        self.assertNotIn("load_state_dict", model.__dict__)

    def test_adapter_missing_extra_shape_and_dtype_fail_before_loading(self):
        model = ModelFixture()
        expected = adapter_parameters(model)
        valid = deepcopy(expected)
        invalid = []
        missing = deepcopy(valid)
        missing.pop(next(iter(missing)))
        invalid.append(missing)
        extra = deepcopy(valid)
        extra["other.lora_A.weight"] = TensorFixture()
        invalid.append(extra)
        shape = deepcopy(valid)
        shape[next(iter(shape))].shape = (9,)
        invalid.append(shape)
        dtype = deepcopy(valid)
        dtype[next(iter(dtype))].dtype = "bf16"
        invalid.append(dtype)
        for state in invalid:
            with self.subTest(state=state), self.assertRaises(ValueError):
                validate_adapter_state(state, expected)
        self.assertEqual(model.load_strict, [])

    def test_scope_cleanup_and_trainable_base_refusal(self):
        model = ModelFixture()
        original = model.load_state_dict
        with self.assertRaisesRegex(RuntimeError, "fixture failure"):
            with lora_model_checkpoint_scope(model, mode="load", base_model_path="/fixed/base"):
                raise RuntimeError("fixture failure")
        self.assertEqual(model.load_state_dict, original)
        self.assertNotIn("load_state_dict", model.__dict__)
        with self.assertRaisesRegex(RuntimeError, "fixture failure"):
            with lora_model_checkpoint_scope(model, mode="save", base_model_path="/fixed/base"):
                raise RuntimeError("fixture failure")
        self.assertEqual(len(model.hooks), 0)
        model.parameters["base.weight"].requires_grad = True
        with self.assertRaisesRegex(ValueError, "frozen"):
            adapter_parameters(model)

    def test_empty_or_non_mapping_payload_is_not_a_valid_adapter_checkpoint(self):
        for value in ({}, [], None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                checkpoint_model_kind(value)


@unittest.skipIf(torch is None, "PyTorch CPU is not installed on this host")
class TorchLoRACheckpointTest(unittest.TestCase):
    def test_full_then_lora_restore_preserves_next_adam_update_rng_and_cursor(self):
        class Toy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.base = torch.nn.Parameter(
                    torch.arange(6, dtype=torch.float32).reshape(3, 2), requires_grad=False
                )
                self.lora_A = torch.nn.Parameter(torch.tensor([[0.2], [0.3], [0.4]]))
                self.lora_B = torch.nn.Parameter(torch.tensor([[0.1, 0.2]]))

            def forward(self, x):
                return x @ (self.base + self.lora_A @ self.lora_B)

        def optimizer(model):
            return torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=0.01)

        def update(model, opt):
            opt.zero_grad()
            model(torch.randn(4, 3)).square().mean().backward()
            opt.step()

        torch.manual_seed(20261103)
        original = Toy()
        opt = optimizer(original)
        update(original, opt)
        full = deepcopy(original.state_dict())
        full_opt = deepcopy(opt.state_dict())
        restored_full = Toy()
        restored_opt = optimizer(restored_full)
        with lora_model_checkpoint_scope(
            restored_full, mode="load", base_model_path="/fixed/base"
        ) as full_receipt:
            restored_full.load_state_dict(full)
        restored_opt.load_state_dict(full_opt)
        self.assertEqual(full_receipt["model_payload"], "full")
        update(restored_full, restored_opt)
        with lora_model_checkpoint_scope(
            restored_full, mode="save", base_model_path="/fixed/base"
        ) as save_receipt:
            model_state = restored_full.state_dict()
        snapshot = {
            "model": model_state,
            "optimizer": restored_opt.state_dict(),
            "extra": {"rng": torch.get_rng_state()},
            "data": {"cursor": 4},
        }
        buffer = io.BytesIO()
        torch.save(snapshot, buffer)
        self.assertEqual(set(model_state), {"lora_A", "lora_B"})
        self.assertEqual(save_receipt["omitted_frozen_keys"], 1)
        update(restored_full, restored_opt)
        expected = deepcopy(restored_full.state_dict())
        expected_opt = deepcopy(restored_opt.state_dict())
        buffer.seek(0)
        snapshot = torch.load(buffer, weights_only=False)
        restored_lora = Toy()
        next_opt = optimizer(restored_lora)
        original_ids = [id(p) for p in restored_lora.parameters()]
        with lora_model_checkpoint_scope(
            restored_lora, mode="load", base_model_path="/fixed/base"
        ) as receipt:
            restored_lora.load_state_dict(snapshot["model"])
        next_opt.load_state_dict(snapshot["optimizer"])
        torch.set_rng_state(snapshot["extra"]["rng"])
        self.assertEqual(snapshot["data"]["cursor"], 4)
        self.assertEqual(original_ids, [id(p) for p in restored_lora.parameters()])
        update(restored_lora, next_opt)
        self.assertEqual(receipt["model_payload"], "lora_only")
        for key, value in expected.items():
            self.assertTrue(torch.equal(value, restored_lora.state_dict()[key]), key)
        for identity, state in expected_opt["state"].items():
            for key, value in state.items():
                self.assertTrue(
                    torch.equal(value, next_opt.state_dict()["state"][identity][key]), key
                )


if __name__ == "__main__":
    unittest.main()
