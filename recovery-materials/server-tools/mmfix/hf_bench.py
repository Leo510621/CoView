"""CPU cost of re-running the policy's slow Qwen2.5-VL image processor per image.

This is the work mm_processor_cache_gb=0 adds for every image that would have been a
processor-cache hit. argv: model_dir image [image ...]
"""
import sys
import time

from PIL import Image
from transformers import AutoImageProcessor

KW = {"min_pixels": 3136, "max_pixels": 2073600,
      "size": {"shortest_edge": 3136, "longest_edge": 2073600}}
proc = AutoImageProcessor.from_pretrained(sys.argv[1], use_fast=False, **KW)
for path in sys.argv[2:]:
    img = Image.open(path).convert("RGB")
    proc(images=[img], return_tensors="pt", **KW)               # warm
    times = []
    for _ in range(5):
        t = time.perf_counter()
        out = proc(images=[img], return_tensors="pt", **KW)
        times.append(time.perf_counter() - t)
    times.sort()
    print(f"{img.size[0]}x{img.size[1]} grid={out['image_grid_thw'].tolist()} "
          f"pixel_values={tuple(out['pixel_values'].shape)} median={times[2] * 1000:.1f} ms "
          f"min={times[0] * 1000:.1f} ms")
