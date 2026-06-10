"""Checkpoint and model-loading helpers for service initialization."""

import importlib
import logging
import os
import time
from typing import Optional

import torch
from loguru import logger

_root_log = logging.getLogger()


def _t(label):
    """Emit a timing marker via the root logger (shows in serving logs)."""
    _root_log.warning("[TIMING:loader] %s at %.3f", label, time.time())


def _fast_load_dit(model_checkpoint_path, dtype, device, attn_implementation):
    """Fast DiT load via init_empty_weights + direct safetensors.

    The default ``AutoModel.from_pretrained`` path spends ~200s on a ~5 GB
    checkpoint here — diagnostics showed the bytes can be moved in ~12 s
    end-to-end. The 16x gap is Python/transformers per-tensor overhead.
    This path builds the model on meta tensors, reads weights with
    ``safetensors.torch.load_file`` (effectively free), and assigns them
    in one ``load_state_dict`` call.

    Raises on failure so the caller can fall back to the slow path.
    """
    from accelerate import init_empty_weights
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModel

    _t("DiT[fast]: AutoConfig.from_pretrained START")
    _t0 = time.time()
    config = AutoConfig.from_pretrained(model_checkpoint_path, trust_remote_code=True)
    _t("DiT[fast]: AutoConfig.from_pretrained DONE (%.1fs)" % (time.time() - _t0))

    _t("DiT[fast]: from_config(meta) START")
    _t0 = time.time()
    with init_empty_weights():
        model = AutoModel.from_config(
            config,
            trust_remote_code=True,
            attn_implementation=attn_implementation,
        )
    _t("DiT[fast]: from_config(meta) DONE (%.1fs)" % (time.time() - _t0))

    safetensors_path = os.path.join(model_checkpoint_path, "model.safetensors")
    _t("DiT[fast]: load_file START")
    _t0 = time.time()
    state = load_file(safetensors_path, device="cpu")
    _t("DiT[fast]: load_file DONE (%.1fs, tensors=%d)" % (time.time() - _t0, len(state)))

    _t("DiT[fast]: state_dict to %s/%s START" % (device, dtype))
    _t0 = time.time()
    state = {k: v.to(device=device, dtype=dtype) for k, v in state.items()}
    if device == "cuda":
        torch.cuda.synchronize()
    _t("DiT[fast]: state_dict to %s/%s DONE (%.1fs)" % (device, dtype, time.time() - _t0))

    _t("DiT[fast]: load_state_dict(assign=True) START")
    _t0 = time.time()
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    _t("DiT[fast]: load_state_dict DONE (%.1fs, missing=%d, unexpected=%d)" % (
        time.time() - _t0, len(missing), len(unexpected)
    ))
    if missing:
        logger.warning("[fast_load_dit] missing keys: %s", missing[:5])
    if unexpected:
        logger.warning("[fast_load_dit] unexpected keys: %s", unexpected[:5])

    # Some buffers (e.g. RoPE freqs, non-persistent) may not be in the
    # checkpoint and are still on meta after load_state_dict(assign=True).
    # Materialize them so .eval() / forward don't trip on meta tensors.
    _t("DiT[fast]: materialize remaining meta tensors START")
    _t0 = time.time()
    n_materialized = 0
    for name, param in list(model.named_parameters()):
        if param.is_meta:
            real = torch.empty_like(param, device=device, dtype=dtype)
            # walk to parent module and replace
            parent = model
            *path, leaf = name.split(".")
            for p in path:
                parent = getattr(parent, p)
            parent._parameters[leaf] = torch.nn.Parameter(real, requires_grad=param.requires_grad)
            n_materialized += 1
    for name, buf in list(model.named_buffers()):
        if buf.is_meta:
            real = torch.empty_like(buf, device=device, dtype=buf.dtype)
            parent = model
            *path, leaf = name.split(".")
            for p in path:
                parent = getattr(parent, p)
            parent._buffers[leaf] = real
            n_materialized += 1
    _t("DiT[fast]: materialize meta DONE (%.1fs, n=%d)" % (time.time() - _t0, n_materialized))

    return model

from acestep import gpu_config
from .init_service_loader_components import InitServiceLoaderComponentsMixin


class InitServiceLoaderMixin(InitServiceLoaderComponentsMixin):
    """Helpers for heavy model component loading."""

    def _cuda_supports_bool_argsort(self) -> bool:
        """Return whether CUDA argsort supports bool tensors on the active device."""
        if not torch.cuda.is_available():
            return True
        target_device = str(getattr(self, "device", "cuda"))
        if not target_device.startswith("cuda"):
            target_device = "cuda"
        try:
            mask_cat = torch.tensor([[True, False]], device=target_device)
            _ = mask_cat.argsort(dim=1, descending=True, stable=True)
            return True
        except RuntimeError as exc:
            logger.debug(
                "[_cuda_supports_bool_argsort] Treating CUDA bool argsort probe failure as unsupported: {}",
                exc,
            )
            return False

    def _apply_cuda_bool_argsort_workaround(self) -> None:
        """Patch dynamic model helpers when bool argsort is unsupported on CUDA."""
        target_device = str(getattr(self, "device", ""))
        if not target_device.startswith("cuda"):
            return
        if self._cuda_supports_bool_argsort():
            return

        model_module_name = getattr(self.model.__class__, "__module__", "")
        if not model_module_name:
            return

        try:
            model_module = importlib.import_module(model_module_name)
        except Exception as exc:
            logger.warning(
                "[initialize_service] Failed to import model module for CUDA bool-argsort workaround: {}",
                exc,
            )
            return

        original_pack_sequences = getattr(model_module, "pack_sequences", None)
        if original_pack_sequences is None:
            return
        if getattr(original_pack_sequences, "__acestep_bool_argsort_patched__", False):
            return

        def _pack_sequences_cuda_compat(hidden1, hidden2, mask1, mask2):
            # ``pack_sequences`` only needs sortable integer-like masks here; keep
            # truthy/falsey semantics while avoiding CUDA bool argsort failures.
            if isinstance(mask1, torch.Tensor) and mask1.is_cuda and mask1.dtype == torch.bool:
                mask1 = mask1.to(torch.int32)
            if isinstance(mask2, torch.Tensor) and mask2.is_cuda and mask2.dtype == torch.bool:
                mask2 = mask2.to(torch.int32)
            return original_pack_sequences(hidden1, hidden2, mask1, mask2)

        _pack_sequences_cuda_compat.__acestep_bool_argsort_patched__ = True
        setattr(model_module, "pack_sequences", _pack_sequences_cuda_compat)
        logger.warning(
            "[initialize_service] Applied CUDA bool-argsort workaround to {}.pack_sequences",
            model_module_name,
        )

    @staticmethod
    def _build_quantization_config(quantization: str):
        """Return a torchao quantization config object for the requested mode."""
        if quantization == "int8_weight_only":
            from torchao.quantization import Int8WeightOnlyConfig
            return Int8WeightOnlyConfig()
        if quantization == "fp8_weight_only":
            from torchao.quantization import Float8WeightOnlyConfig
            return Float8WeightOnlyConfig()
        if quantization == "w8a8_dynamic":
            from torchao.quantization import Int8DynamicActivationInt8WeightConfig, MappingType
            return Int8DynamicActivationInt8WeightConfig(act_mapping_type=MappingType.ASYMMETRIC)
        raise ValueError(f"Unsupported quantization type: {quantization}")

    def _apply_dit_quantization(self, quantization: Optional[str]) -> None:
        """Apply torchao quantization to DiT linear layers when requested."""
        if quantization is None:
            return
        from torchao.quantization import quantize_
        from torchao.quantization.quant_api import _is_linear

        quant_config = self._build_quantization_config(quantization)
        def _dit_filter_fn(module, fqn):
            """Keep only decoder-side DiT linear layers and exclude tokenizers."""
            if not _is_linear(module, fqn):
                return False
            parts = fqn.split(".")
            if not parts or parts[0] != "decoder":
                return False
            for part in parts:
                if part in ("tokenizer", "detokenizer"):
                    return False
            return True

        quantize_(self.model, quant_config, filter_fn=_dit_filter_fn)
        logger.info(f"[initialize_service] DiT quantized with: {quantization}")

    def _load_main_model_from_checkpoint(
        self,
        *,
        model_checkpoint_path: str,
        device: str,
        use_flash_attention: bool,
        compile_model: bool,
        quantization: Optional[str],
    ) -> str:
        """Load DiT, apply compile/quantization options, and return selected attention backend."""
        _t("DiT: import AutoModel START")
        _t0 = time.time()
        from transformers import AutoModel
        _t("DiT: import AutoModel DONE (%.1fs)" % (time.time() - _t0))

        if not os.path.exists(model_checkpoint_path):
            raise FileNotFoundError(f"ACE-Step V1.5 checkpoint not found at {model_checkpoint_path}")

        # List checkpoint contents for diagnostics
        try:
            contents = os.listdir(model_checkpoint_path)
            sizes = {}
            for f in contents:
                fp = os.path.join(model_checkpoint_path, f)
                if os.path.isfile(fp):
                    sizes[f] = os.path.getsize(fp)
            _t("DiT: checkpoint files: %s" % sizes)
        except Exception:
            pass

        if torch.cuda.is_available():
            _t("DiT: CUDA cleanup START")
            _t0 = time.time()
            if getattr(self, "model", None) is not None:
                del self.model
                self.model = None
            torch.cuda.empty_cache()
            try:
                torch.cuda.synchronize()
            except RuntimeError as exc:
                logger.warning(
                    "[initialize_service] cuda.synchronize() failed during pre-load cleanup: {}. "
                    "Continuing with fresh load attempt.",
                    exc,
                )
            _t("DiT: CUDA cleanup DONE (%.1fs)" % (time.time() - _t0))

        if use_flash_attention and self.is_flash_attention_available(device):
            attn_implementation = "flash_attention_2"
        elif device == "cuda" and not gpu_config.cuda_supports_bfloat16():
            logger.info(
                "[initialize_service] Pre-Ampere CUDA detected: using eager "
                "attention for float16 numerical stability."
            )
            attn_implementation = "eager"
        else:
            if use_flash_attention:
                logger.warning(
                    f"[initialize_service] Flash attention requested but unavailable for device={device}. "
                    "Falling back to SDPA."
                )
            attn_implementation = "sdpa"

        attn_candidates = [attn_implementation]
        if "sdpa" not in attn_candidates:
            attn_candidates.append("sdpa")
        if "eager" not in attn_candidates:
            attn_candidates.append("eager")

        _t("DiT: attn_candidates=%s" % attn_candidates)

        last_attn_error = None
        self.model = None
        fast_load_enabled = os.environ.get("ACESTEP_FAST_LOAD") == "1"
        target_device_for_fast = device if device == "cuda" else "cpu"
        for candidate in attn_candidates:
            # Fast path: init_empty_weights + direct safetensors. Gated by env
            # var, falls back to from_pretrained on any failure. See
            # _fast_load_dit() docstring for rationale.
            if fast_load_enabled:
                try:
                    _t("DiT: fast_load START (attn=%s)" % candidate)
                    _t0 = time.time()
                    self.model = _fast_load_dit(
                        model_checkpoint_path,
                        dtype=self.dtype,
                        device=target_device_for_fast,
                        attn_implementation=candidate,
                    )
                    _t("DiT: fast_load DONE (%.1fs, attn=%s)" % (time.time() - _t0, candidate))
                    attn_implementation = candidate
                    break
                except Exception as exc:
                    _t("DiT: fast_load FAILED (%.1fs, attn=%s): %s — falling back" % (
                        time.time() - _t0, candidate, exc
                    ))
                    logger.warning(f"[initialize_service] fast_load failed for {candidate}: {exc}")
                    self.model = None

            try:
                _t("DiT: AutoModel.from_pretrained START (attn=%s)" % candidate)
                _t0 = time.time()
                logger.info(f"[initialize_service] Attempting to load model with attention implementation: {candidate}")
                self.model = AutoModel.from_pretrained(
                    model_checkpoint_path,
                    trust_remote_code=True,
                    attn_implementation=candidate,
                    dtype=self.dtype,
                )
                _t("DiT: AutoModel.from_pretrained DONE (%.1fs, attn=%s)" % (time.time() - _t0, candidate))
                attn_implementation = candidate
                break
            except Exception as exc:
                _t("DiT: AutoModel.from_pretrained FAILED (%.1fs, attn=%s): %s" % (time.time() - _t0, candidate, exc))
                last_attn_error = exc
                logger.warning(f"[initialize_service] Failed to load model with {candidate}: {exc}")

        if self.model is None:
            raise RuntimeError(
                f"Failed to load model with attention implementations {attn_candidates}: {last_attn_error}"
            ) from last_attn_error

        self.model.config._attn_implementation = attn_implementation
        self.config = self.model.config
        self._sync_alignment_config()
        self._apply_cuda_bool_argsort_workaround()

        _t("DiT: .to(device=%s) START" % device)
        _t0 = time.time()
        if not self.offload_to_cpu:
            self.model = self.model.to(device).to(self.dtype)
        elif not self.offload_dit_to_cpu:
            logger.info(f"[initialize_service] Keeping main model on {device} (persistent)")
            self.model = self.model.to(device).to(self.dtype)
        else:
            self.model = self.model.to("cpu").to(self.dtype)
        _t("DiT: .to(device) DONE (%.1fs)" % (time.time() - _t0))

        self.model.eval()

        if compile_model:
            _t("DiT: torch.compile START")
            _t0 = time.time()
            self._ensure_len_for_compile(self.model, "model")
            self.model = torch.compile(self.model)
            _t("DiT: torch.compile DONE (%.1fs)" % (time.time() - _t0))
        self._apply_dit_quantization(quantization)

        _t("DiT: load silence_latent START")
        _t0 = time.time()
        silence_latent_path = os.path.join(model_checkpoint_path, "silence_latent.pt")
        if not os.path.exists(silence_latent_path):
            raise FileNotFoundError(f"Silence latent not found at {silence_latent_path}")
        self.silence_latent = torch.load(silence_latent_path, weights_only=True).transpose(1, 2)
        silence_latent_device = "cpu" if self.offload_to_cpu and self.offload_dit_to_cpu else device
        self.silence_latent = self.silence_latent.to(silence_latent_device).to(self.dtype)
        _t("DiT: load silence_latent DONE (%.1fs)" % (time.time() - _t0))

        if torch.cuda.is_available():
            _t("DiT: GPU memory: %.1f GB allocated, %.1f GB reserved" % (
                torch.cuda.memory_allocated() / 1e9,
                torch.cuda.memory_reserved() / 1e9,
            ))
        return attn_implementation
