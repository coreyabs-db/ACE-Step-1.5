"""Tests for the prebuilt tokenizer cache (acestep/tokenizer_cache.py)."""

import json
import os
import tempfile
import unittest
from unittest.mock import patch

try:
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    from acestep import tokenizer_cache

    _IMPORT_ERROR = None
except Exception as exc:  # pragma: no cover - environment-dependent
    tokenizer_cache = None
    _IMPORT_ERROR = exc

AUDIO_CODES = [f"<|audio_code_{i}|>" for i in range(64)]


def _save_tiny_tokenizer(directory):
    """Save a small fast tokenizer with many additional special tokens."""
    vocab = {"[UNK]": 0, "hello": 1, "world": 2, "bpm": 3, ":": 4}
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        eos_token="<|endoftext|>",
        additional_special_tokens=AUDIO_CODES,
    )
    tok.save_pretrained(directory)
    return tok


@unittest.skipIf(tokenizer_cache is None, f"tokenizer stack unavailable: {_IMPORT_ERROR}")
class TokenizerCacheTests(unittest.TestCase):
    """Round-trip and invalidation behaviour of the tokenizer cache."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = self._tmp.name
        self.reference = _save_tiny_tokenizer(self.dir)

    def tearDown(self):
        self._tmp.cleanup()

    def test_missing_cache_returns_none(self):
        """Without a built cache the loader reports a miss."""
        self.assertIsNone(tokenizer_cache.load_tokenizer_cache(self.dir))

    def test_round_trip_matches_from_pretrained(self):
        """A cached tokenizer encodes, decodes and exposes special tokens like from_pretrained."""
        from transformers import AutoTokenizer

        tokenizer_cache.build_tokenizer_cache(self.dir)
        cached = tokenizer_cache.load_tokenizer_cache(self.dir)
        fresh = AutoTokenizer.from_pretrained(self.dir, use_fast=True)

        self.assertIsNotNone(cached)
        self.assertEqual(type(cached), type(fresh))
        self.assertEqual(len(cached), len(fresh))
        text = "hello world bpm : <|audio_code_7|> <|audio_code_63|>"
        self.assertEqual(cached.encode(text), fresh.encode(text))
        ids = fresh.encode(text)
        self.assertEqual(cached.decode(ids), fresh.decode(ids))
        self.assertEqual(cached.all_special_ids, fresh.all_special_ids)
        self.assertEqual(cached.added_tokens_decoder, fresh.added_tokens_decoder)
        self.assertEqual(cached.eos_token_id, fresh.eos_token_id)
        self.assertEqual(cached.name_or_path, self.dir)

    def test_metadata_records_versions_and_hashes(self):
        """The sidecar records what the cache was built from."""
        tokenizer_cache.build_tokenizer_cache(self.dir)
        with open(os.path.join(self.dir, tokenizer_cache.META_FILENAME)) as f:
            meta = json.load(f)
        self.assertEqual(meta["format"], tokenizer_cache.FORMAT_VERSION)
        self.assertEqual(meta["len"], len(self.reference))
        self.assertIn("tokenizer.json", meta["source_sha256"])
        self.assertEqual(
            {k: meta[k] for k in ("transformers", "tokenizers")},
            tokenizer_cache._runtime_versions(),
        )

    def test_version_mismatch_is_ignored(self):
        """A cache built with other library versions is never used."""
        tokenizer_cache.build_tokenizer_cache(self.dir)
        with patch.object(
            tokenizer_cache,
            "_runtime_versions",
            return_value={"transformers": "0.0.0", "tokenizers": "0.0.0"},
        ):
            self.assertIsNone(tokenizer_cache.load_tokenizer_cache(self.dir))

    def test_changed_source_file_is_ignored(self):
        """Editing a tokenizer file after the cache was built invalidates it."""
        tokenizer_cache.build_tokenizer_cache(self.dir)
        with open(os.path.join(self.dir, "tokenizer_config.json"), "a") as f:
            f.write("\n")
        self.assertIsNone(tokenizer_cache.load_tokenizer_cache(self.dir))

    def test_use_fast_mismatch_is_ignored(self):
        """A cache built for the fast tokenizer is not reused for a slow request."""
        tokenizer_cache.build_tokenizer_cache(self.dir, use_fast=True)
        self.assertIsNone(tokenizer_cache.load_tokenizer_cache(self.dir, use_fast=False))

    def test_corrupt_pickle_is_ignored(self):
        """An unreadable pickle falls back instead of raising."""
        tokenizer_cache.build_tokenizer_cache(self.dir)
        with open(os.path.join(self.dir, tokenizer_cache.CACHE_FILENAME), "wb") as f:
            f.write(b"not a pickle")
        self.assertIsNone(tokenizer_cache.load_tokenizer_cache(self.dir))

    def test_length_mismatch_is_ignored(self):
        """A cache whose recorded vocabulary size disagrees is not used."""
        tokenizer_cache.build_tokenizer_cache(self.dir)
        meta_path = os.path.join(self.dir, tokenizer_cache.META_FILENAME)
        with open(meta_path) as f:
            meta = json.load(f)
        meta["len"] += 1
        with open(meta_path, "w") as f:
            json.dump(meta, f)
        self.assertIsNone(tokenizer_cache.load_tokenizer_cache(self.dir))


if __name__ == "__main__":
    unittest.main()
