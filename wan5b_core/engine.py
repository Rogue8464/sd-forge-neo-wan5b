"""Independent ForgeDiffusionEngine subclass (`Wan5B`) for Wan 2.2 TI2V-5B."""

from __future__ import annotations

import inspect
import logging
from functools import wraps
from typing import Any

import torch

from .architecture import WAN5BConfig
from .i18n import t
from .utils import (
    VAE_SPATIAL_DOWNSAMPLE,
    WAN5B_LATENT_CHANNELS,
    get_wan5b_latent_shape,
    is_patched,
    mark_patched,
)

logger = logging.getLogger("sd-forge-wan5b")

# At 16x spatial upscale, a 32x32 latent tile decodes to 512x512 RGB pixels,
# preventing 64x64 latent tiles (1024x1024 px) from OOMing during tiled VAE decode.
WAN5B_MAX_TILED_LATENT_SIZE = 32
WAN5B_MAX_TILED_OVERLAP = 8


def _update_spatial_factor(val: Any, spatial_scale: int = VAE_SPATIAL_DOWNSAMPLE) -> Any:
    if isinstance(val, int) and not isinstance(val, bool):
        return spatial_scale
    if isinstance(val, tuple):
        if len(val) == 3:
            return (val[0], spatial_scale, spatial_scale)
        if len(val) == 2:
            return (spatial_scale, spatial_scale)
    if isinstance(val, list):
        if len(val) == 3:
            return [val[0], spatial_scale, spatial_scale]
        if len(val) == 2:
            return [spatial_scale, spatial_scale]
    return val


def configure_wan5b_vae_patcher(vae: Any) -> None:
    """Align Forge Neo's VAE patcher metadata from 14B (8x, 16ch) to 5B (16x, 48ch).

    Prevents `tiled_scale_multidim` buffer mismatches (`start + length exceeds dimension size`)
    when Forge Neo falls back to tiled 3D VAE decoding for Wan 2.2 5B.
    """
    if vae is None:
        return

    if hasattr(vae, "latent_channels"):
        vae.latent_channels = WAN5B_LATENT_CHANNELS
    # WanVAE48's final conv has 3 * patch_size^2 = 12 channels before unpatchify(),
    # so Forge Neo auto-detects output_channels=12; actual decoded output is 3 RGB channels.
    if hasattr(vae, "output_channels"):
        vae.output_channels = 3

    for attr in ("upscale_ratio", "downscale_ratio", "upscale_index_formula", "downscale_index_formula"):
        if hasattr(vae, attr):
            setattr(vae, attr, _update_spatial_factor(getattr(vae, attr), VAE_SPATIAL_DOWNSAMPLE))

    decode_tiled_3d = getattr(vae, "decode_tiled_3d", None)
    if callable(decode_tiled_3d) and not is_patched(decode_tiled_3d):

        @wraps(decode_tiled_3d)
        def _wan5b_decode_tiled_3d(samples, *args, **kwargs):
            if "tile_x" in kwargs and isinstance(kwargs["tile_x"], int):
                kwargs["tile_x"] = min(kwargs["tile_x"], WAN5B_MAX_TILED_LATENT_SIZE)
            elif not args and "tile_x" not in kwargs:
                kwargs["tile_x"] = WAN5B_MAX_TILED_LATENT_SIZE
            if "tile_y" in kwargs and isinstance(kwargs["tile_y"], int):
                kwargs["tile_y"] = min(kwargs["tile_y"], WAN5B_MAX_TILED_LATENT_SIZE)
            elif not args and "tile_y" not in kwargs:
                kwargs["tile_y"] = WAN5B_MAX_TILED_LATENT_SIZE
            if "overlap" in kwargs:
                ov = kwargs["overlap"]
                if isinstance(ov, int):
                    kwargs["overlap"] = min(ov, WAN5B_MAX_TILED_OVERLAP)
                elif isinstance(ov, tuple) and len(ov) == 3:
                    kwargs["overlap"] = (
                        ov[0],
                        min(ov[1], WAN5B_MAX_TILED_OVERLAP),
                        min(ov[2], WAN5B_MAX_TILED_OVERLAP),
                    )
                elif isinstance(ov, list) and len(ov) == 3:
                    kwargs["overlap"] = [
                        ov[0],
                        min(ov[1], WAN5B_MAX_TILED_OVERLAP),
                        min(ov[2], WAN5B_MAX_TILED_OVERLAP),
                    ]
            return decode_tiled_3d(samples, *args, **kwargs)

        mark_patched(_wan5b_decode_tiled_3d)
        vae.decode_tiled_3d = _wan5b_decode_tiled_3d


def call_engine_set_shift(
    engine: Any,
    base_cls: type,
    shift: float,
    width: int | None = None,
    height: int | None = None,
) -> float | None:
    """Invoke `base_cls.set_shift` compatibly across both old `(shift)` and new `(shift, width, height)` Forge Neo APIs."""
    params = inspect.signature(base_cls.set_shift).parameters
    if "width" in params and "height" in params:
        w = 1280 if width is None else int(width)
        h = 704 if height is None else int(height)
        return base_cls.set_shift(engine, shift, w, h)
    return base_cls.set_shift(engine, shift)


def build_wan5b_engine_class(wan5b_guess_cls: type) -> type:
    """Create the `Wan5B` ForgeDiffusionEngine class bound to `wan5b_guess_cls`."""
    from backend import memory_management
    from backend.args import dynamic_args
    from backend.diffusion_engine import wan as wan_engine_module
    from backend.diffusion_engine.base import ForgeDiffusionEngine
    from backend.diffusion_engine.wan import Wan

    class Wan5B(Wan):
        """Dedicated diffusion engine for Wan 2.2 TI2V-5B.

        Key differences from Forge Neo's native 14B `Wan` engine:
        - 48-channel latent space with 4x16x16 spatiotemporal compression.
        - Single unified TI2V model (`in_dim=48`, no High/Low noise refiner split).
        - First-frame replacement conditioning (`ti2v_first_frame_latent` + `ti2v_noise_mask`)
          instead of 14B's 36-channel `concat_latent` concatenation.
        """

        matched_guesses = [wan5b_guess_cls]

        def __init__(self, estimated_config: Any, huggingface_components: dict[str, Any]):
            # Clear any stale 14B refiner_shift before Wan.__init__ runs, since 5B is a single model
            # and upstream Wan.__init__ calls super().set_shift(refiner_shift) without width/height.
            if hasattr(wan_engine_module, "refiner_shift"):
                wan_engine_module.refiner_shift = None

            super().__init__(estimated_config, huggingface_components)
            self.is_wan5b = True
            self.latent_channels = WAN5B_LATENT_CHANNELS
            self.opt_C = WAN5B_LATENT_CHANNELS
            self.opt_f = VAE_SPATIAL_DOWNSAMPLE
            self.ti2v_first_frame_latent: torch.Tensor | None = None
            self.ti2v_noise_mask: torch.Tensor | None = None

            configure_wan5b_vae_patcher(self.forge_objects.vae)

            dynamic_args.wan5b = True
            dynamic_args.wan5b_first_frame_latent = None
            dynamic_args.wan5b_noise_mask = None
            dynamic_args.concat_latent = None

            # Default shift for Wan 2.2 TI2V-5B is 5.0 unless user explicitly overrides.
            if getattr(self, "use_shift", False):
                try:
                    self.set_shift(WAN5BConfig.sample_shift)
                except Exception as exc:
                    logger.debug(t("log.skip_default_shift", error=exc))

        def set_shift(
            self,
            shift: float,
            width: int | None = None,
            height: int | None = None,
            *args,
            **kwargs,
        ) -> float | None:
            # Call ForgeDiffusionEngine.set_shift directly to bypass upstream Wan.set_shift
            # dropping width/height arguments in newer Forge Neo builds.
            return call_engine_set_shift(self, ForgeDiffusionEngine, shift, width=width, height=height)

        def clear_references(self):
            super().clear_references()
            self.ti2v_first_frame_latent = None
            self.ti2v_noise_mask = None
            dynamic_args.wan5b_first_frame_latent = None
            dynamic_args.wan5b_noise_mask = None
            dynamic_args.concat_latent = None

        @torch.inference_mode()
        def image_to_video(self, length: int, latent_shape: list[int]) -> torch.Tensor:
            """Prepare Wan 2.2 TI2V-5B first-frame replacement latent and noise mask.

            Mirrors ComfyUI `Wan22ImageToVideoLatent`:
            - Encodes `self.start_image` into a 48-channel latent.
            - Locks frames `[:t_start]` with `noise_mask = 0.0` and keeps remaining frames `1.0`.
            - Never sets `dynamic_args.concat_latent` (5B keeps `in_dim = 48`).
            """
            if self.start_image is None:
                raise SystemError(t("err.no_start_image"))

            memory_management.logger.info(t("log.ti2v_first_frame"))

            start_image = self.start_image.movedim(1, -1)  # [B_img, H, W, 3]
            latent_temp = self.forge_objects.vae.encode(start_image[:, :, :, :3])
            latent_temp = self.forge_objects.vae.first_stage_model.process_in(latent_temp)
            if latent_temp.ndim == 4:
                latent_temp = latent_temp.unsqueeze(2)

            t_total = latent_shape[2]
            t_start = min(latent_temp.shape[2], t_total)

            latent = torch.zeros(latent_shape, device=latent_temp.device, dtype=latent_temp.dtype)
            mask = torch.ones(
                (latent_shape[0], 1, t_total, latent_shape[-2], latent_shape[-1]),
                device=latent_temp.device,
                dtype=latent_temp.dtype,
            )

            latent[:, :, :t_start, :, :] = latent_temp[:, :, :t_start, :, :]
            mask[:, :, :t_start, :, :] = 0.0

            # Store normalized first-frame reference & mask for sampling hook
            self.ti2v_first_frame_latent = latent.detach().cpu()
            self.ti2v_noise_mask = mask.detach().cpu()
            dynamic_args.wan5b_first_frame_latent = self.ti2v_first_frame_latent
            dynamic_args.wan5b_noise_mask = self.ti2v_noise_mask
            dynamic_args.concat_latent = None

            self.start_image = None
            return latent

        @torch.inference_mode()
        def encode_first_stage(self, x: torch.Tensor) -> torch.Tensor:
            b, _, h, w = x.shape
            x_single = x[0].mul(0.5).add(0.5).unsqueeze(0)  # [1, 3, H, W] in [0, 1]

            in_dim = self.forge_objects.unet.model.diffusion_model.in_dim
            if in_dim != WAN5B_LATENT_CHANNELS:
                raise AssertionError(t("err.expected_48ch_dit", in_dim=in_dim))

            if b == 1 and not dynamic_args.is_referencing:
                # Single-frame img2img
                sample = self.forge_objects.vae.encode(x_single.movedim(1, -1))
                sample = self.forge_objects.vae.first_stage_model.process_in(sample)
                dynamic_args.wan5b_first_frame_latent = None
                dynamic_args.wan5b_noise_mask = None
                dynamic_args.concat_latent = None
                return sample.to(x)

            # TI2V video mode (b = target video frame count)
            self.start_image = x_single.cpu()
            latent_shape = list(get_wan5b_latent_shape(batch_size=1, frames=b, height=h, width=w))
            latent = self.image_to_video(b, latent_shape)
            return latent.to(x)

    Wan5B.__name__ = "Wan5B"
    Wan5B.__qualname__ = "Wan5B"
    return Wan5B
