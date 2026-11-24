"""CPU tests for the 1920x1088 letterbox frame and its unchanged 4x4 tile geometry."""

import unittest

import numpy as np
from PIL import Image

from collab_vlm.research_plan import evidence, multi_local
from collab_vlm.research_plan.evidence import (
    BLOCK_HEIGHT,
    BLOCK_WIDTH,
    FRAME_SHAPE,
    LETTERBOX_FILL,
    BlockPacket,
    EvidenceError,
    cell_slice,
    load_image,
)


def gradient(width, height):
    yy, xx = np.mgrid[:height, :width]
    return np.stack((xx % 251, yy % 241, (xx + yy) % 239), axis=-1).astype(np.uint8)


def content_box(frame):
    """Bounding box of non-padding pixels as (left, top, right, bottom)."""
    mask = np.any(frame != LETTERBOX_FILL, axis=-1)
    rows, columns = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    return columns[0], rows[0], columns[-1] + 1, rows[-1] + 1


class EvidenceFrameTests(unittest.TestCase):
    def test_native_1080p_is_copied_unscaled_between_padding_rows(self):
        source = gradient(1920, 1080) | 1  # no pixel equals the black fill
        frame = load_image(source)
        self.assertEqual(frame.shape, FRAME_SHAPE)
        np.testing.assert_array_equal(frame[4:1084], source)
        self.assertTrue(
            np.all(frame[:4] == LETTERBOX_FILL) and np.all(frame[1084:] == LETTERBOX_FILL)
        )

    def test_every_source_keeps_its_aspect_ratio(self):
        for width, height in ((1280, 720), (800, 450), (1600, 900), (100, 100), (47, 73)):
            frame = load_image(gradient(width, height) | 1)
            left, top, right, bottom = content_box(frame)
            self.assertEqual(frame.shape, FRAME_SHAPE)
            self.assertAlmostEqual((right - left) / (bottom - top), width / height, delta=0.01)
            self.assertTrue(right - left == 1920 or bottom - top == 1088)
            self.assertLessEqual(abs(left - (1920 - right)), 1)
            self.assertLessEqual(abs(top - (1088 - bottom)), 1)

    def test_grid_gives_sixteen_identical_480x272_tiles_with_unchanged_ids(self):
        frame = load_image(gradient(1920, 1080))
        menu = multi_local.candidate_menu()
        self.assertEqual(list(menu), ["T%02d" % index for index in range(1, 17)])
        self.assertEqual(menu["T06"], {"x": 4, "y": 4, "w": 4, "h": 4})
        crops = [multi_local.crop_cells(frame, menu[key]) for key in menu]
        self.assertEqual({crop.shape for crop in crops}, {(272, 480, 3)})
        np.testing.assert_array_equal(
            np.concatenate(
                [np.concatenate(crops[row * 4 : row * 4 + 4], axis=1) for row in range(4)], axis=0
            ),
            frame,
        )
        self.assertEqual((BLOCK_WIDTH, BLOCK_HEIGHT), (120, 68))
        self.assertEqual(frame[cell_slice(255)].shape, (68, 120, 3))

    def test_block_packets_use_rectangular_cells_and_reject_the_old_square(self):
        frame = load_image(gradient(1920, 1080))
        packet = BlockPacket.extract(frame, [0, 17, 255], {"view": "UAV1"})
        self.assertEqual(packet.pixels.shape, (3, 68, 120, 3))
        rendered = packet.render()
        self.assertEqual(rendered.shape, FRAME_SHAPE)
        np.testing.assert_array_equal(rendered[cell_slice(17)], frame[cell_slice(17)])
        self.assertTrue(np.all(rendered[cell_slice(1)] == 127))
        self.assertEqual(packet.metadata()["image_transform"], evidence.IMAGE_TRANSFORM)
        with self.assertRaises(EvidenceError):
            BlockPacket.extract(np.zeros((512, 512, 3), np.uint8), [0], {})

    def test_selector_whole_image_views_keep_the_former_pixel_area(self):
        from api_pipeline.multi_region_helper import SELECTOR_VIEW_MAX_PIXELS, _selector_view

        frame = load_image(gradient(1920, 1080))
        view = _selector_view(frame)
        self.assertLessEqual(view.shape[0] * view.shape[1], SELECTOR_VIEW_MAX_PIXELS)
        self.assertAlmostEqual(view.shape[1] / view.shape[0], 1920 / 1088, delta=0.01)
        small = frame[:272, :480]
        self.assertIs(_selector_view(small), small)

    def test_pil_input_matches_array_input(self):
        source = gradient(1280, 720)
        np.testing.assert_array_equal(load_image(Image.fromarray(source)), load_image(source))


if __name__ == "__main__":
    unittest.main()
