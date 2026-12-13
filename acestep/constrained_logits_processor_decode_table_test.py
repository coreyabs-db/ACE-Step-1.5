"""Tests for the batched vocab decode used by MetadataConstrainedLogitsProcessor init."""

import os
import unittest
from unittest.mock import patch

try:
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    from acestep.constrained_logits_processor import MetadataConstrainedLogitsProcessor

    _IMPORT_ERROR = None
except Exception as exc:  # pragma: no cover - environment-dependent
    MetadataConstrainedLogitsProcessor = None
    _IMPORT_ERROR = exc

CORPUS = [
    "bpm: 120\ncaption: an upbeat pop song with bright synths",
    "keyscale: G major, F♯ minor, B♭ major\nlanguage: en",
    "  indented   text with\ttabs and trailing spaces   ",
    "duration: 30\ntimesignature: 4",
]


def _byte_level_tokenizer():
    """A small byte-level BPE tokenizer (same decoder family as the 5Hz LM)."""
    backend = Tokenizer(models.BPE())
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    backend.train_from_iterator(CORPUS, trainers.BpeTrainer(vocab_size=300, show_progress=False))
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        eos_token="<|endoftext|>",
        additional_special_tokens=[f"<|audio_code_{i}|>" for i in range(32)],
    )


def _bare_processor(tokenizer):
    """Processor instance without running the heavy __init__."""
    proc = MetadataConstrainedLogitsProcessor.__new__(MetadataConstrainedLogitsProcessor)
    proc.tokenizer = tokenizer
    return proc


@unittest.skipIf(MetadataConstrainedLogitsProcessor is None, f"imports unavailable: {_IMPORT_ERROR}")
class VocabDecodeTableTests(unittest.TestCase):
    """The batched table must match per-token decode exactly."""

    def setUp(self):
        self.tok = _byte_level_tokenizer()

    def test_table_matches_per_token_decode(self):
        """Every entry equals tokenizer.decode([id])."""
        with patch.dict(os.environ, {"ACESTEP_FAST_LOAD": "1"}):
            table = _bare_processor(self.tok)._build_vocab_decode_table()
        self.assertIsNotNone(table)
        self.assertEqual(len(table), len(self.tok))
        self.assertEqual(table, [self.tok.decode([i]) for i in range(len(self.tok))])

    def test_table_honours_clean_up_tokenization_spaces(self):
        """The table applies the same post-processing as PreTrainedTokenizerFast._decode."""
        self.tok.clean_up_tokenization_spaces = True
        with patch.dict(os.environ, {"ACESTEP_FAST_LOAD": "1"}):
            table = _bare_processor(self.tok)._build_vocab_decode_table()
        self.assertEqual(table, [self.tok.decode([i]) for i in range(len(self.tok))])

    def test_disabled_without_fast_load(self):
        """Without ACESTEP_FAST_LOAD=1 the processor keeps per-token decode."""
        with patch.dict(os.environ, {"ACESTEP_FAST_LOAD": "0"}):
            self.assertIsNone(_bare_processor(self.tok)._build_vocab_decode_table())

    def test_slow_tokenizer_falls_back(self):
        """Tokenizers without a Rust backend use per-token decode."""

        class _SlowTokenizer:
            def __len__(self):
                return 3

            def decode(self, ids):
                return f"tok{ids[0]}"

        proc = _bare_processor(_SlowTokenizer())
        with patch.dict(os.environ, {"ACESTEP_FAST_LOAD": "1"}):
            self.assertIsNone(proc._build_vocab_decode_table())
        self.assertEqual(proc._decode_token_id(2), "tok2")

    def test_decode_token_id_uses_table_when_present(self):
        """_decode_token_id reads the table instead of calling the tokenizer."""
        proc = _bare_processor(self.tok)
        proc._vocab_decode_table = ["a", "b", "c"]
        self.assertEqual(proc._decode_token_id(1), "b")


if __name__ == "__main__":
    unittest.main()
