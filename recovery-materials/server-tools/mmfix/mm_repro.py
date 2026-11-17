"""Deterministic repro of the vLLM 0.11.0 'Expected a cached item for mm_hash' assertion.

Drives the installed vLLM's own BaseMultiModalProcessor._merge_mm_kwargs with its
own MultiModalProcessorSenderCache / MultiModalReceiverCache. Items are sized like the
policy's real Qwen2.5-VL inputs (pixel_values [patches, 1176] fp32 + image_grid_thw).
No model, no GPU.
"""
import types

import torch
from vllm.multimodal import cache as C
from vllm.multimodal.inputs import (MultiModalBatchedField, MultiModalFieldElem,
                                    MultiModalKwargsItem)
from vllm.multimodal.processing import BaseMultiModalProcessor

GiB = 1 << 30


class _MM:
    def __init__(self, gb):
        self.mm_processor_cache_gb = gb
        self.mm_processor_cache_type = "lru"


class _Model:
    def __init__(self, gb):
        self._mm = _MM(gb)

    def get_multimodal_config(self):
        return self._mm


def item(patches):
    pv = MultiModalFieldElem("image", "pixel_values", torch.zeros(patches, 1176), MultiModalBatchedField())
    thw = MultiModalFieldElem("image", "image_grid_thw", torch.zeros(3, dtype=torch.int64),
                              MultiModalBatchedField())
    return MultiModalKwargsItem.from_elems([pv, thw])


FAKE = types.SimpleNamespace(_recompute_cached_prompt_update=lambda u, i: u)


def request(sender, receiver, hashes, items):
    """One add_request: P0 _merge_mm_kwargs exactly as vLLM runs it, then P1 mirror."""
    cached = sender.is_cached(hashes)
    missing = [items[h] for h, c in zip(hashes, cached) if not c]
    kwargs, _ = BaseMultiModalProcessor._merge_mm_kwargs(
        FAKE, sender, mm_hashes={"image": hashes},
        mm_missing_kwargs={"image": missing}, mm_missing_prompt_updates={"image": [[] for _ in missing]})
    for h, k in zip(hashes, kwargs["image"]):
        receiver.get_and_update_item(k, h)
    return ["hit" if c else "miss" for c in cached]


def scenario(order):
    size = C.MultiModalCache.get_item_size(item(5244))       # one 1932x532 evidence composite
    model = _Model(3.5 * size / GiB)                          # room for 3 such items
    sender, receiver = C.MultiModalProcessorSenderCache(model), C.MultiModalReceiverCache(model)
    items = {h: item(5244) for h in "ABCD"}
    for h in "ABC":                                           # fill: A is now least recently used
        request(sender, receiver, [h], items)
    try:
        status = request(sender, receiver, order, items)
        return f"{order}: OK {status}"
    except AssertionError as error:
        return f"{order}: AssertionError: {error}"


print("item bytes (5244 patches):", C.MultiModalCache.get_item_size(item(5244)))
print("item bytes (planner sheet 4080 patches):", C.MultiModalCache.get_item_size(item(4080)))
print(scenario(["A", "D"]))   # cached LRU-tail item first -> touched before the insert
print(scenario(["D", "A"]))   # new item first -> its insert evicts A, then A is looked up

# The fix: with mm_processor_cache_gb == 0 neither cache exists.
vcfg = types.SimpleNamespace(model_config=_Model(0),
                             parallel_config=types.SimpleNamespace(_api_process_count=1, data_parallel_size=1,
                                                                   data_parallel_external_lb=False))
reg = types.SimpleNamespace(supports_multimodal_inputs=lambda m: True)
print("gb=0 -> sender:", C.processor_cache_from_config(vcfg, reg),
      "receiver:", C.engine_receiver_cache_from_config(vcfg, reg))
vcfg.model_config = _Model(4)
print("gb=4 (run default) -> sender:", type(C.processor_cache_from_config(vcfg, reg)).__name__,
      "receiver:", type(C.engine_receiver_cache_from_config(vcfg, reg)).__name__)
