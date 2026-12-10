"""Wan 2.2 TI2V-5B architecture config, 48-channel latent format, and weight detection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch

# 48-channel normalization constants from ComfyUI `comfy/latent_formats.py` (class Wan22)
WAN22_5B_LATENTS_MEAN: list[float] = [
    -0.2289, -0.0052, -0.1323, -0.2339, -0.2799, 0.0174, 0.1838, 0.1557,
    -0.1382, 0.0542, 0.2813, 0.0891, 0.1570, -0.0098, 0.0375, -0.1825,
    -0.2246, -0.1207, -0.0698, 0.5109, 0.2665, -0.2108, -0.2158, 0.2502,
    -0.2055, -0.0322, 0.1109, 0.1567, -0.0729, 0.0899, -0.2799, -0.1230,
    -0.0313, -0.1649, 0.0117, 0.0723, -0.2839, -0.2083, -0.0520, 0.3748,
    0.0152, 0.1957, 0.1433, -0.2944, 0.3573, -0.0548, -0.1681, -0.0667,
]

WAN22_5B_LATENTS_STD: list[float] = [
    0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.4990, 0.4818, 0.5013,
    0.8158, 1.0344, 0.5894, 1.0901, 0.6885, 0.6165, 0.8454, 0.4978,
    0.5759, 0.3523, 0.7135, 0.6804, 0.5833, 1.4146, 0.8986, 0.5659,
    0.7069, 0.5338, 0.4889, 0.4917, 0.4069, 0.4999, 0.6866, 0.4093,
    0.5709, 0.6065, 0.6415, 0.4944, 0.5726, 1.2042, 0.5458, 1.6887,
    0.3971, 1.0600, 0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744,
]

WAN22_5B_LATENT_RGB_FACTORS: list[list[float]] = [
    [0.0119, 0.0103, 0.0046],
    [-0.1062, -0.0504, 0.0165],
    [0.0140, 0.0409, 0.0491],
    [-0.0813, -0.0677, 0.0607],
    [0.0656, 0.0851, 0.0808],
    [0.0264, 0.0463, 0.0912],
    [0.0295, 0.0326, 0.0590],
    [-0.0244, -0.0270, 0.0025],
    [0.0443, -0.0102, 0.0288],
    [-0.0465, -0.0090, -0.0205],
    [0.0359, 0.0236, 0.0082],
    [-0.0776, 0.0854, 0.1048],
    [0.0564, 0.0264, 0.0561],
    [0.0006, 0.0594, 0.0418],
    [-0.0319, -0.0542, -0.0637],
    [-0.0268, 0.0024, 0.0260],
    [0.0539, 0.0265, 0.0358],
    [-0.0359, -0.0312, -0.0287],
    [-0.0285, -0.1032, -0.1237],
    [0.1041, 0.0537, 0.0622],
    [-0.0086, -0.0374, -0.0051],
    [0.0390, 0.0670, 0.2863],
    [0.0069, 0.0144, 0.0082],
    [0.0006, -0.0167, 0.0079],
    [0.0313, -0.0574, -0.0232],
    [-0.1454, -0.0902, -0.0481],
    [0.0714, 0.0827, 0.0447],
    [-0.0304, -0.0574, -0.0196],
    [0.0401, 0.0384, 0.0204],
    [-0.0758, -0.0297, -0.0014],
    [0.0568, 0.1307, 0.1372],
    [-0.0055, -0.0310, -0.0380],
    [0.0239, -0.0305, 0.0325],
    [-0.0663, -0.0673, -0.0140],
    [-0.0416, -0.0047, -0.0023],
    [0.0166, 0.0112, -0.0093],
    [-0.0211, 0.0011, 0.0331],
    [0.1833, 0.1466, 0.2250],
    [-0.0368, 0.0370, 0.0295],
    [-0.3441, -0.3543, -0.2008],
    [-0.0479, -0.0489, -0.0420],
    [-0.0660, -0.0153, 0.0800],
    [-0.0101, 0.0068, 0.0156],
    [-0.0690, -0.0452, -0.0927],
    [-0.0145, 0.0041, 0.0015],
    [0.0421, 0.0451, 0.0373],
    [0.0504, -0.0483, -0.0356],
    [-0.0837, 0.0168, 0.0055],
]

WAN22_5B_LATENT_RGB_FACTORS_BIAS: list[float] = [0.0317, -0.0878, -0.1388]


@dataclass(frozen=True)
class WAN5BConfig:
    """Canonical architectural specification for Wan 2.2 TI2V-5B."""

    model_type: str = "WAN_5B"
    dit_model_type: str = "t2v"
    in_dim: int = 48
    out_dim: int = 48
    dim: int = 3072
    ffn_dim: int = 14336
    freq_dim: int = 256
    text_dim: int = 4096
    num_heads: int = 24
    num_layers: int = 30
    patch_size: tuple[int, int, int] = (1, 2, 2)
    text_len: int = 512
    window_size: tuple[int, int] = (-1, -1)
    qk_norm: bool = True
    cross_attn_norm: bool = True
    eps: float = 1e-6
    vae_channels: int = 48
    spatial_downsample: int = 16
    temporal_downsample: int = 4
    sample_shift: float = 5.0
    sample_fps: int = 24
    sample_steps: int = 50
    sample_guide_scale: float = 5.0

    def to_unet_config(self) -> dict[str, Any]:
        return {
            "model_type": self.dit_model_type,
            "patch_size": self.patch_size,
            "text_len": self.text_len,
            "in_dim": self.in_dim,
            "dim": self.dim,
            "ffn_dim": self.ffn_dim,
            "freq_dim": self.freq_dim,
            "text_dim": self.text_dim,
            "out_dim": self.out_dim,
            "num_heads": self.num_heads,
            "num_layers": self.num_layers,
            "window_size": self.window_size,
            "qk_norm": self.qk_norm,
            "cross_attn_norm": self.cross_attn_norm,
            "eps": self.eps,
        }


def detect_wan5b_state_dict(state_dict: Mapping[str, Any] | None) -> bool:
    """Return True if `state_dict` belongs to Wan 2.2 TI2V-5B rather than 14B Wan 2.1/2.2.

    Wan 2.2 TI2V-5B uniquely has `patch_embedding.weight` with shape `[3072, 48, 1, 2, 2]`.
    Works for raw checkpoints as well as `model.diffusion_model.`-prefixed state dicts.
    """
    if not state_dict:
        return False
    for key, tensor in state_dict.items():
        if key.endswith("patch_embedding.weight") and hasattr(tensor, "shape"):
            shape = tuple(tensor.shape)
            if len(shape) == 5 and shape[0] == 3072 and shape[1] == 48:
                return True
    return False


def detect_wan5b_vae_state_dict(state_dict: Mapping[str, Any] | None) -> bool:
    """Return True if `state_dict` belongs to the 48-channel Wan 2.2 VAE (`WanVAE38`)."""
    if not state_dict:
        return False
    for key, tensor in state_dict.items():
        if not hasattr(tensor, "shape"):
            continue
        shape = tuple(tensor.shape)
        if key.endswith("conv2.weight") and len(shape) >= 2 and shape[0] == 48 and shape[1] == 48:
            return True
        if key.endswith("encoder.conv1.weight") and len(shape) == 5 and shape[1] == 12:
            return True
    return False


try:
    from huggingface_guess import latent as _hf_latent

    _LatentBase = _hf_latent.Wan21
except ImportError:  # pragma: no cover - standalone test fallback

    class _LatentBase:  # type: ignore[no-redef]
        scale_factor = 1.0


class Wan22LatentFormat(_LatentBase):
    """48-channel, 16x spatial downscale latent format for Wan 2.2 TI2V-5B."""

    latent_channels = 48
    latent_dimensions = 3
    spacial_downscale_ratio = 16
    temporal_downscale_ratio = 4
    latent_rgb_factors = WAN22_5B_LATENT_RGB_FACTORS
    latent_rgb_factors_bias = WAN22_5B_LATENT_RGB_FACTORS_BIAS

    def __init__(self):
        self.scale_factor = 1.0
        self.taesd_decoder_name = "lighttaew2_2"
        self.latents_mean = torch.tensor(WAN22_5B_LATENTS_MEAN, dtype=torch.float32).view(
            1, self.latent_channels, 1, 1, 1
        )
        self.latents_std = torch.tensor(WAN22_5B_LATENTS_STD, dtype=torch.float32).view(
            1, self.latent_channels, 1, 1, 1
        )

    def process_in(self, latent: torch.Tensor) -> torch.Tensor:
        mean = self.latents_mean.to(device=latent.device, dtype=latent.dtype)
        std = self.latents_std.to(device=latent.device, dtype=latent.dtype)
        if latent.ndim == 4:
            mean = mean.squeeze(2)
            std = std.squeeze(2)
        return (latent - mean) * self.scale_factor / std

    def process_out(self, latent: torch.Tensor) -> torch.Tensor:
        mean = self.latents_mean.to(device=latent.device, dtype=latent.dtype)
        std = self.latents_std.to(device=latent.device, dtype=latent.dtype)
        if latent.ndim == 4:
            mean = mean.squeeze(2)
            std = std.squeeze(2)
        return latent * std / self.scale_factor + mean


def build_wan5b_guess_class(base_cls: type | None = None) -> type:
    """Build the `WAN22_TI2V_5B` guess class compatible with `huggingface_guess.model_list`.

    If `base_cls` is not provided, imports `huggingface_guess.model_list.WAN21_T2V` when
    available and falls back to a minimal standalone base for unit tests.
    """
    if base_cls is None:
        try:
            from huggingface_guess import model_list

            base_cls = model_list.WAN21_T2V
        except ImportError:

            class _StandaloneWanBase:
                huggingface_repo = "Wan-AI/Wan2.1-T2V-14B"
                unet_config = {"image_model": "wan2.1", "model_type": "t2v"}
                unet_extra_config = {}
                sampling_settings = {"shift": 8.0}
                latent_format = Wan22LatentFormat
                supported_inference_dtypes = [torch.float16, torch.bfloat16, torch.float32]
                vae_key_prefix = ["vae."]
                text_encoder_key_prefix = ["text_encoders."]
                unet_target = "transformer"
                vae_target = "vae"

                @classmethod
                def matches(cls, unet_config, state_dict=None):
                    for k, v in cls.unet_config.items():
                        if k not in unet_config or unet_config[k] != v:
                            return False
                    return True

                def __init__(self, unet_config):
                    self.unet_config = unet_config.copy()
                    self.sampling_settings = self.sampling_settings.copy()
                    self.latent_format = self.latent_format()
                    self.memory_usage_factor = self.unet_config.get("dim", 2000) / 2000

                def clip_target(self, state_dict: dict):
                    return {"umt5xxl": "text_encoder"}

            base_cls = _StandaloneWanBase

    class WAN22_TI2V_5B(base_cls):  # type: ignore[valid-type,misc]
        """Dedicated huggingface_guess entry for Wan 2.2 TI2V-5B (48ch, dim=3072)."""

        # Reuse Forge Neo's existing local Wan HF pipeline config (UMT5-XXL + scheduler).
        # Keeping "Wan" in repo_name also triggers `dynamic_args.wan = True`.
        huggingface_repo = "Wan-AI/Wan2.1-T2V-14B"

        unet_config = {
            "image_model": "wan2.1",
            "model_type": "t2v",
            "in_dim": 48,
        }

        sampling_settings = {
            "shift": WAN5BConfig.sample_shift,
        }

        unet_extra_config = {}
        latent_format = Wan22LatentFormat

        @classmethod
        def matches(cls, unet_config: dict[str, Any], state_dict: Mapping[str, Any] | None = None) -> bool:
            if detect_wan5b_state_dict(state_dict):
                return True
            if unet_config.get("image_model") != "wan2.1":
                return False
            if unet_config.get("in_dim") == 48:
                return True
            if unet_config.get("dim") == 3072 and unet_config.get("out_dim") == 48:
                return True
            return False

        def __init__(self, unet_config: dict[str, Any]):
            merged = WAN5BConfig().to_unet_config()
            merged.update(unet_config)
            merged["in_dim"] = 48
            merged["out_dim"] = 48
            merged["model_type"] = "t2v"
            super().__init__(merged)
            self.is_wan5b = True

    WAN22_TI2V_5B.__name__ = "WAN22_TI2V_5B"
    WAN22_TI2V_5B.__qualname__ = "WAN22_TI2V_5B"
    return WAN22_TI2V_5B
