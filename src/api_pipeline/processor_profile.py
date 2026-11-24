"""Shared explicit small-policy image bounds; legacy default remains 512 square."""

from __future__ import annotations

SMALL_POLICY_MIN_PIXELS = 56 * 56
SMALL_POLICY_MAX_PIXELS = 1920 * 1080


def small_policy_image_kwargs(supplied=None, *, max_pixels=SMALL_POLICY_MAX_PIXELS):
    """Use the same explicit cap at processor loading and vLLM invocation."""
    if supplied is not None and not isinstance(supplied, dict):
        raise ValueError("small-policy processor overrides must be a dictionary")
    values = {} if supplied is None else dict(supplied)
    if set(values) - {"use_fast", "min_pixels", "max_pixels", "size"}:
        raise ValueError("unsupported small-policy multimodal processor override")
    if values.get("use_fast", False) is not False:
        raise ValueError("the small policy requires the same slow image processor")
    if type(max_pixels) is not int or max_pixels < SMALL_POLICY_MIN_PIXELS:
        raise ValueError("configured small-policy maximum must be an integer >=56*56 pixels")
    maximum = values.get("max_pixels", max_pixels)
    if type(maximum) is not int or maximum != max_pixels:
        raise ValueError(
            "per-prompt image cap differs from the explicitly configured shared profile"
        )
    minimum = values.get("min_pixels", SMALL_POLICY_MIN_PIXELS)
    if type(minimum) is not int or minimum != SMALL_POLICY_MIN_PIXELS:
        raise ValueError("the canonical small-policy minimum is exactly 56*56 pixels")
    expected_size = {"shortest_edge": SMALL_POLICY_MIN_PIXELS, "longest_edge": max_pixels}
    size = values.get("size", expected_size)
    if (
        type(size) is not dict
        or set(size) != set(expected_size)
        or any(
            type(size[key]) is not int or size[key] != value for key, value in expected_size.items()
        )
    ):
        raise ValueError(
            "small-policy nested size must match explicit minimum and maximum pixel bounds"
        )
    # from_pretrained can restore the serialized size dictionary after setting
    # max_pixels attributes. Pass both representations explicitly and identically.
    return {
        "use_fast": False,
        "min_pixels": SMALL_POLICY_MIN_PIXELS,
        "max_pixels": max_pixels,
        "size": dict(expected_size),
    }


def apply_small_policy_image_profile(image_processor, *, max_pixels=SMALL_POLICY_MAX_PIXELS):
    """Normalize only runtime image bounds after historical config loading.

    Some serialized processors restore ``size`` after constructor kwargs. Keep
    both representations consistent in memory, preserving every other setting
    and leaving all source files and model weights untouched.
    """
    if any(not hasattr(image_processor, name) for name in ("min_pixels", "max_pixels", "size")):
        raise ValueError("the small-policy runtime requires explicit Qwen image size bounds")
    before = {
        "min_pixels": image_processor.min_pixels,
        "max_pixels": image_processor.max_pixels,
        "size": dict(image_processor.size),
    }
    expected = small_policy_image_kwargs(max_pixels=max_pixels)
    image_processor.min_pixels = expected["min_pixels"]
    image_processor.max_pixels = expected["max_pixels"]
    image_processor.size = dict(expected["size"])
    # Check observed properties rather than assuming deserialization/setters
    # respected the assignments. An ignored nested size remains a hard failure.
    effective = {
        "min_pixels": image_processor.min_pixels,
        "max_pixels": image_processor.max_pixels,
        "size": dict(image_processor.size),
    }
    small_policy_image_kwargs(effective, max_pixels=max_pixels)
    profile = (
        "canonical512_min3136_max262144_v1"
        if max_pixels == SMALL_POLICY_MAX_PIXELS
        else f"explicit_min{SMALL_POLICY_MIN_PIXELS}_max{max_pixels}_v2"
    )
    return {
        "profile": profile,
        "before": before,
        "effective": effective,
        "overridden": before != effective,
        "application": "in-memory post-deserialization CoView image profile",
        "source_files_modified": False,
        "model_weights_modified": False,
        "equivalence_scope": "HF and vLLM use the identical explicit processor bounds; source/crop pixels are not rewritten",
    }
