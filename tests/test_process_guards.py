"""Source ownership checks; no network or accuracy assertions."""

import copy
import json

import numpy as np
import pytest
from PIL import Image

from api_pipeline.core import Contract, save_image
from api_pipeline.debug import Trace, tracing
from api_pipeline.run import resolve_regions, validate_source_ownership


def sources(tmp_path):
    images = {}
    for index, name in enumerate(("local", "remote", "other_camera", "cross")):
        path = tmp_path / (name + ".png")
        save_image(path, np.random.default_rng(index).integers(0, 256, (32, 32, 3), dtype=np.uint8))
        images[name] = {"image": str(path)}
    sample = {
        "question": "Which vehicle matches?",
        "local_view": "UAV1",
        "views": {"UAV1": "local", "UAV2": "remote", "UAV3": "other_camera"},
        "collaborators": ["UAV2", "UAV3"],
        "cross_case_image": "cross",
        "source_group": "anchor_case",
        "cross_case_source_group": "other_case",
    }
    contract = Contract(
        "A vehicle is visible.",
        "Its correspondence is unknown.",
        "UAV2",
        "Return the corresponding vehicle.",
        "1/8",
    )
    return sample, contract, images


@pytest.mark.parametrize("anchor", ["local", "remote", "other_camera"])
@pytest.mark.parametrize("alias", ["id", "path", "symlink", "pixels"])
def test_cross_source_cannot_reuse_any_anchor_view(tmp_path, anchor, alias):
    sample, contract, images = sources(tmp_path)
    if alias == "id":
        sample["cross_case_image"] = anchor
    elif alias == "path":
        images["cross"]["image"] = images[anchor]["image"]
    elif alias == "symlink":
        link = tmp_path / "alias.png"
        link.symlink_to(images[anchor]["image"])
        images["cross"]["image"] = str(link)
    else:
        with Image.open(images[anchor]["image"]) as original:
            original.save(images["cross"]["image"])

    class NoCalls:
        def complete(self, *args, **kwargs):
            pytest.fail("invalid source ownership must fail before an API call")

    with tracing(Trace(tmp_path / "trace", "fault_injection")):
        with pytest.raises(ValueError, match="debug_source_ownership"):
            resolve_regions(NoCalls(), sample, contract, images, tmp_path / "episode")
    events = [
        json.loads(line) for line in (tmp_path / "trace/debug.jsonl").read_text().splitlines()
    ]
    event = next(row for row in events if row["tag"] == "debug_source_ownership")
    assert event["status"] == "fail"
    row = next(row for row in event["output"]["comparisons"] if row["anchor_image_id"] == anchor)
    assert row["identical_rgb_pixels"] is True


def test_valid_external_source_records_ids_paths_and_direct_pixel_checks(tmp_path):
    sample, contract, images = sources(tmp_path)
    before = copy.deepcopy(sample)
    with tracing(Trace(tmp_path / "trace", "unit_test")):
        ownership = validate_source_ownership(sample, contract, images)
    assert sample == before and all(ownership["checks"].values())
    assert ownership["source_bindings"] == {"local": "local", "remote": "remote", "cross": "cross"}
    assert {row["anchor_image_id"] for row in ownership["comparisons"]} == {
        "local",
        "remote",
        "other_camera",
    }
    event = json.loads((tmp_path / "trace/debug.jsonl").read_text())
    assert event["status"] == "pass"
    assert all(
        row["resolved_path"].startswith(str(tmp_path)) for row in event["input"]["anchor_sources"]
    )
    assert all("artifact" in row["pixels"] for row in event["input"]["anchor_sources"])
