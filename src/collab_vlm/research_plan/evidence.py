"""Canonical source grids and actual transmitted block packets."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Sequence
import numpy as np
from PIL import Image, ImageOps

# Width x height. 1080 / 16 is not an integer; 1088 / 16 is, and the 8 extra
# rows are letterbox padding, so a native 1920x1080 source is copied unscaled.
FRAME_WIDTH = 1920
FRAME_HEIGHT = 1088
FRAME_SIZE = (FRAME_WIDTH, FRAME_HEIGHT)
FRAME_SHAPE = (FRAME_HEIGHT, FRAME_WIDTH, 3)
GRID = 16
BLOCK_WIDTH = FRAME_WIDTH // GRID
BLOCK_HEIGHT = FRAME_HEIGHT // GRID
CELL_COUNT = GRID * GRID
LETTERBOX_FILL = 0
IMAGE_TRANSFORM = "whole_source_letterbox_1920x1088_grid16_v2"
assert FRAME_WIDTH % GRID == 0 and FRAME_HEIGHT % GRID == 0


class EvidenceError(ValueError):
    """Evidence fails a pixel, block-count, or intervention invariant."""


def _frozen(pixels: np.ndarray) -> np.ndarray:
    # Bytes-backed arrays cannot regain write access via setflags(write=True).
    value = np.asarray(pixels, dtype=np.uint8)
    return np.frombuffer(value.tobytes(), dtype=np.uint8).reshape(value.shape)


def _freeze_metadata(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze_metadata(child) for key, child in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(_freeze_metadata(child) for child in value)
    return value


def _plain_metadata(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _plain_metadata(child) for key, child in value.items()}
    if isinstance(value, tuple):
        return [_plain_metadata(child) for child in value]
    return value


def letterbox(image: Image.Image) -> Image.Image:
    """Fit the whole source at its own aspect ratio, centred on a padded frame."""
    width, height = image.size
    scale = min(FRAME_WIDTH / width, FRAME_HEIGHT / height)
    size = (min(FRAME_WIDTH, max(1, round(width * scale))),
            min(FRAME_HEIGHT, max(1, round(height * scale))))
    if size != image.size:
        image = image.resize(size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", FRAME_SIZE, (LETTERBOX_FILL,) * 3)
    canvas.paste(image, ((FRAME_WIDTH - size[0]) // 2, (FRAME_HEIGHT - size[1]) // 2))
    return canvas


def load_image(value: Any) -> np.ndarray:
    """Read RGB pixels and apply the common whole-source letterbox transform."""

    if isinstance(value, (str, Path)):
        with Image.open(value) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
            image.load()
    elif isinstance(value, Image.Image):
        image = ImageOps.exif_transpose(value).convert("RGB")
    elif isinstance(value, np.ndarray):
        if value.dtype != np.uint8 or value.ndim != 3 or value.shape[2] != 3:
            raise EvidenceError("source array must be HxWx3 RGB uint8")
        if min(value.shape[:2]) < 1:
            raise EvidenceError("source image is empty")
        image = Image.fromarray(value)
    else:
        raise EvidenceError("image must be a path, PIL image, or RGB uint8 array")
    if image.size != FRAME_SIZE:
        image = letterbox(image)
    return _frozen(np.asarray(image))


class NativeGrid:
    """One consistent source-content transform with 256 usable cells."""

    def __init__(self, image: Any) -> None:
        self.pixels = load_image(image)

    @property
    def image(self) -> Image.Image:
        return Image.fromarray(self.pixels.copy())

    @property
    def cells(self) -> tuple[int, ...]:
        return tuple(range(CELL_COUNT))


def _canonical(pixels: np.ndarray) -> np.ndarray:
    if (
        not isinstance(pixels, np.ndarray)
        or pixels.dtype != np.uint8
        or pixels.shape != FRAME_SHAPE
    ):
        raise EvidenceError("evidence must be canonical %dx%d RGB uint8" % FRAME_SIZE)
    return pixels


def checked_cells(value: Sequence[int], *, count: int | None = None) -> tuple[int, ...]:
    cells = tuple(value)
    if (
        not cells
        or any(type(cell) is not int or not 0 <= cell < CELL_COUNT for cell in cells)
        or cells != tuple(sorted(set(cells)))
    ):
        raise EvidenceError("cells must be sorted unique integer IDs in 0..255")
    if count is not None and len(cells) != count:
        raise EvidenceError("selected block count does not match the required count")
    return cells


def cell_slice(cell: int) -> tuple[slice, slice]:
    row, column = divmod(cell, GRID)
    return (slice(row * BLOCK_HEIGHT, (row + 1) * BLOCK_HEIGHT),
            slice(column * BLOCK_WIDTH, (column + 1) * BLOCK_WIDTH))


@dataclass(frozen=True, eq=False)
class BlockPacket:
    """Only the selected block pixels and IDs cross the simulated image channel.

    ``cells`` record source locations.  Control packets use the original remote
    locations as ``display_cells`` so all four presentations have the same mask
    geometry.  Presentation canvases are reconstructed by the receiver and are
    never counted as transmitted image pixels.
    """

    cells: tuple[int, ...]
    pixels: np.ndarray
    source: Mapping[str, Any]
    display_cells: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        cells = checked_cells(self.cells)
        display = cells if self.display_cells is None else checked_cells(self.display_cells, count=len(cells))
        if (
            not isinstance(self.pixels, np.ndarray)
            or self.pixels.dtype != np.uint8
            or self.pixels.shape != (len(cells), BLOCK_HEIGHT, BLOCK_WIDTH, 3)
        ):
            raise EvidenceError("packet pixels must contain exactly N RGB %dx%d blocks"
                                % (BLOCK_WIDTH, BLOCK_HEIGHT))
        object.__setattr__(self, "cells", cells)
        object.__setattr__(self, "display_cells", display)
        object.__setattr__(self, "pixels", _frozen(self.pixels))
        object.__setattr__(self, "source", _freeze_metadata(self.source))

    @classmethod
    def extract(
        cls,
        image: np.ndarray,
        cells: Sequence[int],
        source: Mapping[str, Any],
        *,
        display_cells: Sequence[int] | None = None,
    ) -> "BlockPacket":
        pixels = _canonical(image)
        selected = checked_cells(cells)
        blocks = np.stack([pixels[cell_slice(cell)] for cell in selected])
        return cls(selected, blocks, source, None if display_cells is None else tuple(display_cells))

    @property
    def block_count(self) -> int:
        return len(self.cells)

    @property
    def raw_pixel_bytes(self) -> int:
        return int(self.pixels.nbytes)

    def render(self) -> np.ndarray:
        result = np.full(FRAME_SHAPE, 127, dtype=np.uint8)
        assert self.display_cells is not None
        for cell, block in zip(self.display_cells, self.pixels):
            result[cell_slice(cell)] = block
        return _frozen(result)

    def metadata(self) -> dict[str, Any]:
        return {
            "source_cells": list(self.cells),
            "display_cells": list(self.display_cells or ()),
            "block_count": self.block_count,
            "raw_pixel_bytes": self.raw_pixel_bytes,
            "source": _plain_metadata(self.source),
            "image_transform": IMAGE_TRANSFORM,
        }
