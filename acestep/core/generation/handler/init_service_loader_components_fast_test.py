"""Tests for the fast VAE / text-encoder load paths (ACESTEP_FAST_LOAD=1)."""

import os
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

import torch
from torch import nn

try:
    from safetensors.torch import save_file

    from acestep.core.generation.handler import init_service_loader_components as components

    _IMPORT_ERROR = None
except Exception as exc:  # pragma: no cover - environment-dependent
    components = None
    _IMPORT_ERROR = exc


class _TinyModule(nn.Module):
    """Small module with a parameter-free buffer, like RoPE's inv_freq."""

    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(4, 3)
        self.norm = nn.LayerNorm(3)
        self.register_buffer("inv_freq", torch.arange(3, dtype=torch.float32), persistent=False)


class _TinyConfigurable(_TinyModule):
    """_TinyModule with the diffusers ConfigMixin hook the VAE path calls."""

    def __init__(self):
        super().__init__()
        self.registered = {}

    def register_to_config(self, **kwargs):
        self.registered.update(kwargs)


def _reference_state():
    torch.manual_seed(0)
    ref = _TinyModule()
    return {k: v.detach().clone().to(torch.bfloat16) for k, v in ref.state_dict().items()}


class _Host(components.InitServiceLoaderComponentsMixin if components else object):
    """Minimal host for the components mixin."""

    def __init__(self, offload_to_cpu=False):
        self.offload_to_cpu = offload_to_cpu
        self.dtype = torch.bfloat16
        self.vae = None
        self.text_encoder = None
        self.text_tokenizer = None

    def _get_vae_dtype(self, _device="cpu"):
        return torch.bfloat16

    def _ensure_len_for_compile(self, module, name):  # pragma: no cover - compile not used
        return None


class _RecordingModule:
    """Stand-in for a from_pretrained result that records .to() calls."""

    def __init__(self):
        self.to_calls = []
        self.eval_called = False

    def to(self, value):
        self.to_calls.append(value)
        return self

    def eval(self):
        self.eval_called = True
        return self


@unittest.skipIf(components is None, f"imports unavailable: {_IMPORT_ERROR}")
class AssignSafetensorsTests(unittest.TestCase):
    """_assign_safetensors must reproduce the checkpoint exactly or raise."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self._tmp.name, "model.safetensors")
        self.state = _reference_state()
        save_file(self.state, self.path)

    def tearDown(self):
        self._tmp.cleanup()

    def test_loads_exact_weights_onto_meta_module(self):
        """Weights land on the target device/dtype with identical values."""
        from accelerate import init_empty_weights

        with init_empty_weights():
            model = _TinyModule()
        model = components._assign_safetensors(model, self.path, "cpu", torch.bfloat16)
        for name, tensor in model.state_dict().items():
            self.assertTrue(torch.equal(tensor, self.state[name]), name)
            self.assertEqual(tensor.dtype, torch.bfloat16)
        self.assertTrue(all(p.requires_grad for p in model.parameters()))
        self.assertFalse(model.inv_freq.is_meta)

    def test_missing_key_raises(self):
        """A checkpoint that does not cover every parameter is rejected."""
        partial = {k: v for k, v in self.state.items() if k != "norm.weight"}
        save_file(partial, self.path)
        from accelerate import init_empty_weights

        with init_empty_weights():
            model = _TinyModule()
        with self.assertRaises(RuntimeError):
            components._assign_safetensors(model, self.path, "cpu", torch.bfloat16)


@unittest.skipIf(components is None, f"imports unavailable: {_IMPORT_ERROR}")
class TextEncoderFastPathTests(unittest.TestCase):
    """_load_text_encoder_and_tokenizer with ACESTEP_FAST_LOAD=1."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.checkpoint_dir = self._tmp.name
        enc_dir = os.path.join(self.checkpoint_dir, "Qwen3-Embedding-0.6B")
        os.makedirs(enc_dir)
        self.state = _reference_state()
        save_file(self.state, os.path.join(enc_dir, "model.safetensors"))

    def tearDown(self):
        self._tmp.cleanup()

    def _fake_transformers(self, from_config):
        self.from_pretrained = Mock(return_value=_RecordingModule())
        return types.SimpleNamespace(
            AutoModel=types.SimpleNamespace(from_config=from_config, from_pretrained=self.from_pretrained),
            AutoTokenizer=types.SimpleNamespace(from_pretrained=Mock(return_value="tokenizer")),
            AutoConfig=types.SimpleNamespace(from_pretrained=Mock(return_value="config")),
        )

    def test_fast_path_assigns_weights_without_from_pretrained(self):
        """The encoder is built on meta and filled from safetensors."""
        fake = self._fake_transformers(from_config=lambda config: _TinyModule())
        with patch.dict(os.environ, {"ACESTEP_FAST_LOAD": "1"}), patch.dict(
            "sys.modules", {"transformers": fake}
        ):
            host = _Host()
            host._load_text_encoder_and_tokenizer(checkpoint_dir=self.checkpoint_dir, device="cpu")

        self.from_pretrained.assert_not_called()
        self.assertEqual(host.text_tokenizer, "tokenizer")
        self.assertIsInstance(host.text_encoder, _TinyModule)
        self.assertFalse(host.text_encoder.training)
        for name, tensor in host.text_encoder.state_dict().items():
            self.assertTrue(torch.equal(tensor, self.state[name]), name)
        # Final .to(dtype) applies to buffers too, same as the from_pretrained path.
        self.assertEqual(host.text_encoder.inv_freq.dtype, torch.bfloat16)

    def test_fast_path_failure_falls_back_to_from_pretrained(self):
        """Any fast-path error falls back to the original loader."""

        def broken_from_config(config):
            raise RuntimeError("boom")

        fake = self._fake_transformers(from_config=broken_from_config)
        with patch.dict(os.environ, {"ACESTEP_FAST_LOAD": "1"}), patch.dict(
            "sys.modules", {"transformers": fake}
        ):
            host = _Host()
            host._load_text_encoder_and_tokenizer(checkpoint_dir=self.checkpoint_dir, device="cuda")

        self.from_pretrained.assert_called_once()
        self.assertEqual(host.text_encoder.to_calls, ["cuda", torch.bfloat16])
        self.assertTrue(host.text_encoder.eval_called)

    def test_fast_path_disabled_by_default(self):
        """Without the env flag the original from_pretrained path runs."""
        from_config = Mock()
        fake = self._fake_transformers(from_config=from_config)
        with patch.dict(os.environ, {"ACESTEP_FAST_LOAD": "0"}), patch.dict(
            "sys.modules", {"transformers": fake}
        ):
            host = _Host()
            host._load_text_encoder_and_tokenizer(checkpoint_dir=self.checkpoint_dir, device="cuda")

        from_config.assert_not_called()
        self.from_pretrained.assert_called_once()


@unittest.skipIf(components is None, f"imports unavailable: {_IMPORT_ERROR}")
class VaeFastPathTests(unittest.TestCase):
    """_load_vae_model with ACESTEP_FAST_LOAD=1."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.checkpoint_dir = self._tmp.name
        vae_dir = os.path.join(self.checkpoint_dir, "vae")
        os.makedirs(vae_dir)
        self.state = _reference_state()
        save_file(self.state, os.path.join(vae_dir, "diffusion_pytorch_model.safetensors"))

    def tearDown(self):
        self._tmp.cleanup()

    def _fake_diffusers(self, from_config):
        self.from_pretrained = Mock(return_value=_RecordingModule())
        oobleck = types.SimpleNamespace(
            load_config=Mock(return_value={}),
            from_config=from_config,
            from_pretrained=self.from_pretrained,
        )
        models_mod = types.SimpleNamespace(AutoencoderOobleck=oobleck)
        return {"diffusers": types.SimpleNamespace(models=models_mod), "diffusers.models": models_mod}

    def test_fast_path_assigns_weights(self):
        """The VAE is built on meta, filled from safetensors, and records its load path."""
        modules = self._fake_diffusers(from_config=lambda config: _TinyConfigurable())
        with patch.dict(os.environ, {"ACESTEP_FAST_LOAD": "1"}), patch.dict("sys.modules", modules):
            host = _Host()
            host._load_vae_model(checkpoint_dir=self.checkpoint_dir, device="cpu", compile_model=False)

        self.from_pretrained.assert_not_called()
        self.assertFalse(host.vae.training)
        self.assertEqual(host.vae.registered, {"_name_or_path": os.path.join(self.checkpoint_dir, "vae")})
        for name, tensor in host.vae.state_dict().items():
            self.assertTrue(torch.equal(tensor, self.state[name]), name)

    def test_fast_path_failure_falls_back_to_from_pretrained(self):
        """A fast-path error falls back and applies the original .to() sequence."""

        def broken_from_config(config):
            raise RuntimeError("boom")

        modules = self._fake_diffusers(from_config=broken_from_config)
        with patch.dict(os.environ, {"ACESTEP_FAST_LOAD": "1"}), patch.dict("sys.modules", modules):
            host = _Host()
            host._load_vae_model(checkpoint_dir=self.checkpoint_dir, device="cuda", compile_model=False)

        self.from_pretrained.assert_called_once()
        self.assertEqual(host.vae.to_calls, ["cuda", torch.bfloat16])
        self.assertTrue(host.vae.eval_called)


if __name__ == "__main__":
    unittest.main()
