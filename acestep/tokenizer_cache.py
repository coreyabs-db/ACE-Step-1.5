"""Prebuilt tokenizer cache for fast cold starts.

``AutoTokenizer.from_pretrained`` on the 5Hz LM takes ~25 s on server CPUs.
The LM tokenizer carries 65,535 additional special tokens (one per audio code),
and transformers 4.57's ``PreTrainedTokenizerFast.__init__`` checks every
special token against a Python *list* of added tokens, which is quadratic in
the number of added tokens. The work is deterministic, so it can be done once
when the model is packaged: build the tokenizer, pickle it next to the
checkpoint, and unpickle it at startup (~0.5 s).

The cache is used only when it provably matches the runtime: same cache format,
same transformers and tokenizers versions, and byte-identical tokenizer source
files (sha256). In every other case ``load_tokenizer_cache`` returns ``None``
and the caller falls back to ``from_pretrained``, so a stale or incompatible
cache costs time, never correctness.
"""

import hashlib
import json
import os
import pickle
import time
from typing import Any, Dict, Optional

from loguru import logger

CACHE_FILENAME = "tokenizer_cache.pkl"
META_FILENAME = "tokenizer_cache.json"
FORMAT_VERSION = 1

# Files ``from_pretrained`` may read for a fast tokenizer. Their hashes are
# stored at build time; any change invalidates the cache.
SOURCE_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
)


def _sha256(path: str, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def _source_hashes(model_dir: str) -> Dict[str, str]:
    hashes = {}
    for name in SOURCE_FILES:
        path = os.path.join(model_dir, name)
        if os.path.isfile(path):
            hashes[name] = _sha256(path)
    return hashes


def _runtime_versions() -> Dict[str, str]:
    import tokenizers
    import transformers

    return {"transformers": transformers.__version__, "tokenizers": tokenizers.__version__}


def build_tokenizer_cache(model_dir: str, use_fast: bool = True) -> str:
    """Build the tokenizer with ``from_pretrained`` and cache it in ``model_dir``.

    Run this in the same environment (transformers/tokenizers versions) that
    will load the model; ``load_tokenizer_cache`` ignores the cache otherwise.
    Returns the path of the pickle.
    """
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=use_fast)
    cache_path = os.path.join(model_dir, CACHE_FILENAME)
    tmp_path = cache_path + ".tmp"
    with open(tmp_path, "wb") as f:
        pickle.dump(tokenizer, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp_path, cache_path)

    meta: Dict[str, Any] = {
        "format": FORMAT_VERSION,
        "use_fast": use_fast,
        "len": len(tokenizer),
        "class": type(tokenizer).__name__,
        "source_sha256": _source_hashes(model_dir),
        **_runtime_versions(),
    }
    with open(os.path.join(model_dir, META_FILENAME), "w") as f:
        json.dump(meta, f, indent=2, sort_keys=True)
    return cache_path


def load_tokenizer_cache(model_dir: str, use_fast: bool = True) -> Optional[Any]:
    """Return the cached tokenizer for ``model_dir``, or ``None`` if unusable."""
    cache_path = os.path.join(model_dir, CACHE_FILENAME)
    meta_path = os.path.join(model_dir, META_FILENAME)
    if not (os.path.isfile(cache_path) and os.path.isfile(meta_path)):
        return None
    try:
        start = time.time()
        with open(meta_path) as f:
            meta = json.load(f)
        expected = {"format": FORMAT_VERSION, "use_fast": use_fast, **_runtime_versions()}
        mismatched = {k: {"cache": meta.get(k), "runtime": v} for k, v in expected.items() if meta.get(k) != v}
        if mismatched:
            logger.warning(f"[tokenizer_cache] Ignoring {cache_path}: {mismatched}")
            return None
        if meta.get("source_sha256") != _source_hashes(model_dir):
            logger.warning(f"[tokenizer_cache] Ignoring {cache_path}: tokenizer files changed since it was built")
            return None
        with open(cache_path, "rb") as f:
            tokenizer = pickle.load(f)
        if len(tokenizer) != meta.get("len"):
            logger.warning(
                f"[tokenizer_cache] Ignoring {cache_path}: len {len(tokenizer)} != recorded {meta.get('len')}"
            )
            return None
        # from_pretrained records the directory it loaded from; mirror that.
        tokenizer.name_or_path = model_dir
        logger.info(
            f"[tokenizer_cache] Loaded {type(tokenizer).__name__} from {cache_path} "
            f"in {time.time() - start:.2f}s (len={len(tokenizer)})"
        )
        return tokenizer
    except Exception as exc:
        logger.warning(f"[tokenizer_cache] Failed to load {cache_path} ({exc}); falling back to from_pretrained")
        return None
