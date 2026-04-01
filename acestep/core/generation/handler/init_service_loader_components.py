"""VAE and text component loading helpers for service initialization."""

import logging
import os
import time

import torch

_root_log = logging.getLogger()


def _t(label):
    """Emit a timing marker via the root logger (shows in serving logs)."""
    _root_log.warning("[TIMING:components] %s at %.3f", label, time.time())


class InitServiceLoaderComponentsMixin:
    """Load VAE and text components used during service initialization.

    Host contract:
        The concrete host in the MRO must provide ``offload_to_cpu``, ``dtype``,
        ``_get_vae_dtype(device)``, and ``_ensure_len_for_compile(module, name)``.
        The helpers also assign ``self.vae``, ``self.text_encoder``, and
        ``self.text_tokenizer`` as side effects.
    """

    def _load_vae_model(self, *, checkpoint_dir: str, device: str, compile_model: bool) -> str:
        """Load the VAE checkpoint and return its resolved path."""
        _t("VAE: import AutoencoderOobleck START")
        _t0 = time.time()
        from diffusers.models import AutoencoderOobleck
        _t("VAE: import AutoencoderOobleck DONE (%.1fs)" % (time.time() - _t0))

        vae_checkpoint_path = os.path.join(checkpoint_dir, "vae")
        if not os.path.exists(vae_checkpoint_path):
            raise FileNotFoundError(f"VAE checkpoint not found at {vae_checkpoint_path}")

        _t("VAE: from_pretrained START")
        _t0 = time.time()
        self.vae = AutoencoderOobleck.from_pretrained(vae_checkpoint_path)
        _t("VAE: from_pretrained DONE (%.1fs)" % (time.time() - _t0))

        _t("VAE: .to(device=%s) START" % device)
        _t0 = time.time()
        if not self.offload_to_cpu:
            vae_dtype = self._get_vae_dtype(device)
            self.vae = self.vae.to(device).to(vae_dtype)
        else:
            vae_dtype = self._get_vae_dtype("cpu")
            self.vae = self.vae.to("cpu").to(vae_dtype)
        _t("VAE: .to(device) DONE (%.1fs)" % (time.time() - _t0))

        self.vae.eval()

        if compile_model:
            _t("VAE: torch.compile START")
            _t0 = time.time()
            self._ensure_len_for_compile(self.vae, "vae")
            self.vae = torch.compile(self.vae)
            _t("VAE: torch.compile DONE (%.1fs)" % (time.time() - _t0))

        if torch.cuda.is_available():
            _t("VAE: GPU memory: %.1f GB allocated, %.1f GB reserved" % (
                torch.cuda.memory_allocated() / 1e9,
                torch.cuda.memory_reserved() / 1e9,
            ))
        return vae_checkpoint_path

    def _load_text_encoder_and_tokenizer(self, *, checkpoint_dir: str, device: str) -> str:
        """Load the text tokenizer and embedding model, then return its path."""
        _t("TextEnc: import AutoModel+AutoTokenizer START")
        _t0 = time.time()
        from transformers import AutoModel, AutoTokenizer
        _t("TextEnc: import AutoModel+AutoTokenizer DONE (%.1fs)" % (time.time() - _t0))

        text_encoder_path = os.path.join(checkpoint_dir, "Qwen3-Embedding-0.6B")
        if not os.path.exists(text_encoder_path):
            raise FileNotFoundError(f"Text encoder not found at {text_encoder_path}")

        _t("TextEnc: AutoTokenizer.from_pretrained START")
        _t0 = time.time()
        self.text_tokenizer = AutoTokenizer.from_pretrained(text_encoder_path)
        _t("TextEnc: AutoTokenizer.from_pretrained DONE (%.1fs)" % (time.time() - _t0))

        _t("TextEnc: AutoModel.from_pretrained START")
        _t0 = time.time()
        self.text_encoder = AutoModel.from_pretrained(text_encoder_path)
        _t("TextEnc: AutoModel.from_pretrained DONE (%.1fs)" % (time.time() - _t0))

        _t("TextEnc: .to(device=%s) START" % device)
        _t0 = time.time()
        if not self.offload_to_cpu:
            self.text_encoder = self.text_encoder.to(device).to(self.dtype)
        else:
            cpu_dtype = self._get_vae_dtype("cpu")
            self.text_encoder = self.text_encoder.to("cpu").to(cpu_dtype)
        _t("TextEnc: .to(device) DONE (%.1fs)" % (time.time() - _t0))

        self.text_encoder.eval()

        if torch.cuda.is_available():
            _t("TextEnc: GPU memory: %.1f GB allocated, %.1f GB reserved" % (
                torch.cuda.memory_allocated() / 1e9,
                torch.cuda.memory_reserved() / 1e9,
            ))
        return text_encoder_path
