"""_words_to_bool must equal the original per-token shift formula bit for bit."""

import unittest

import numpy as np

from api_pipeline.action_constraints import _words_to_bool


def reference(words, vocab_size):
    indices = np.arange(vocab_size)
    return ((words[:, indices // 32] >> (indices % 32)) & 1).astype(np.bool_)


class MaskUnpackTests(unittest.TestCase):
    def test_matches_reference_on_random_words(self):
        rng = np.random.default_rng(7)
        for vocab in (32, 33, 151, 4096 + 5):
            words = rng.integers(0, 2**32, size=(6, (vocab + 31) // 32), dtype=np.uint32)
            np.testing.assert_array_equal(_words_to_bool(words, vocab), reference(words, vocab))

    def test_single_bit_positions(self):
        vocab = 96
        words = np.zeros((vocab, 3), dtype=np.uint32)
        for token in range(vocab):
            words[token, token // 32] = np.uint32(1) << np.uint32(token % 32)
        np.testing.assert_array_equal(_words_to_bool(words, vocab), np.eye(vocab, dtype=bool))


if __name__ == "__main__":
    unittest.main()
