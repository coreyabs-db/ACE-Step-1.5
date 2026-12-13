"""VAE and text component loading helpers for service initialization."""

import logging
import os
import time

import torch
from loguru import logger

_root_log = logging.getLogger()


def _t(label):
    """Emit a timing marker via the root logger (shows in serving logs)."""
    _root_log.warning("[TIMING:components] %s at %.3f", label, time.time())


def _fast_load_enabled() -> bool:
    """Fast component loading is opt-in, same switch as the DiT fast path."""
    return os.environ.get("ACESTEP_FAST_LOAD") == "1"


def _assign_safetensors(model, safetensors_path, device, dtype):
    """Load a meta-initialized module's weights straight onto ``device``.

    Mirrors ``_fast_load_dit``: read the safetensors file directly to the
    target device, cast to ``dtype``, and ``load_state_dict(assign=True)``.
    ``from_pretrained`` instead materializes weights on the CPU and runs
    per-tensor CPU ops (dtype casts, copies); those were ~20x slower in the
    serving container than on a cluster (35 s vs 1.6 s for the text encoder).

    Raises on any key mismatch or leftover meta tensor so the caller can fall
    back to ``from_pretrained``.
    """
    from safetensors.torch import load_file

    state = load_file(safetensors_path, device=str(device))
    if dtype is not None:
        state = {k: v.to(dtype) for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    if missing or unexpected:
        raise RuntimeError(
            f"state dict mismatch: missing={list(missing)[:5]} unexpected={list(unexpected)[:5]}"
        )
    still_meta = [n for n, p in model.named_parameters() if p.is_meta]
    still_meta += [n for n, b in model.named_buffers() if b.is_meta]
    if still_meta:
        raise RuntimeError(f"tensors left on meta device: {still_meta[:5]}")
    return model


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

        target_device = "cpu" if self.offload_to_cpu else device
        vae_dtype = self._get_vae_dtype(target_device)

        self.vae = None
        if _fast_load_enabled():
            _t("VAE[fast]: load START")
            _t0 = time.time()
            try:
                from accelerate import init_empty_weights

                with init_empty_weights():
                    vae = AutoencoderOobleck.from_config(AutoencoderOobleck.load_config(vae_checkpoint_path))
                # from_pretrained records the directory it loaded from; mirror that
                # (the checkpoint's config.json carries the original author's path).
                vae.register_to_config(_name_or_path=vae_checkpoint_path)
                self.vae = _assign_safetensors(
                    vae,
                    os.path.join(vae_checkpoint_path, "diffusion_pytorch_model.safetensors"),
                    target_device,
                    vae_dtype,
                )
                _t("VAE[fast]: load DONE (%.1fs)" % (time.time() - _t0))
            except Exception as exc:
                _t("VAE[fast]: load FAILED (%.1fs): %s — falling back" % (time.time() - _t0, exc))
                logger.warning(f"[initialize_service] VAE fast load failed: {exc}")
                self.vae = None

        if self.vae is None:
            _t("VAE: from_pretrained START")
            _t0 = time.time()
            self.vae = AutoencoderOobleck.from_pretrained(vae_checkpoint_path)
            _t("VAE: from_pretrained DONE (%.1fs)" % (time.time() - _t0))

        _t("VAE: .to(device=%s) START" % target_device)
        _t0 = time.time()
        self.vae = self.vae.to(target_device).to(vae_dtype)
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

        target_device = "cpu" if self.offload_to_cpu else device
        target_dtype = self._get_vae_dtype("cpu") if self.offload_to_cpu else self.dtype

        self.text_encoder = None
        if _fast_load_enabled():
            _t("TextEnc[fast]: load START")
            _t0 = time.time()
            try:
                from accelerate import init_empty_weights
                from transformers import AutoConfig

                # Weights, buffers and outputs match from_pretrained exactly. One
                # metadata difference: config.dtype reports the checkpoint dtype
                # (bfloat16) instead of the float32 that from_pretrained leaves
                # behind before the cast below. Nothing reads it.
                with init_empty_weights():
                    encoder = AutoModel.from_config(AutoConfig.from_pretrained(text_encoder_path))
                self.text_encoder = _assign_safetensors(
                    encoder,
                    os.path.join(text_encoder_path, "model.safetensors"),
                    target_device,
                    target_dtype,
                )
                _t("TextEnc[fast]: load DONE (%.1fs)" % (time.time() - _t0))
            except Exception as exc:
                _t("TextEnc[fast]: load FAILED (%.1fs): %s — falling back" % (time.time() - _t0, exc))
                logger.warning(f"[initialize_service] Text encoder fast load failed: {exc}")
                self.text_encoder = None

        if self.text_encoder is None:
            _t("TextEnc: AutoModel.from_pretrained START")
            _t0 = time.time()
            self.text_encoder = AutoModel.from_pretrained(text_encoder_path)
            _t("TextEnc: AutoModel.from_pretrained DONE (%.1fs)" % (time.time() - _t0))

        _t("TextEnc: .to(device=%s) START" % target_device)
        _t0 = time.time()
        self.text_encoder = self.text_encoder.to(target_device).to(target_dtype)
        _t("TextEnc: .to(device) DONE (%.1fs)" % (time.time() - _t0))

        self.text_encoder.eval()

        if torch.cuda.is_available():
            _t("TextEnc: GPU memory: %.1f GB allocated, %.1f GB reserved" % (
                torch.cuda.memory_allocated() / 1e9,
                torch.cuda.memory_reserved() / 1e9,
            ))
        return text_encoder_path
