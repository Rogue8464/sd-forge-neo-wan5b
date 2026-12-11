"""Sampling pipeline patches and non-invasive Forge Neo runtime registration for WAN_5B."""

from __future__ import annotations

import logging
from functools import wraps
from typing import Any

import torch

from .architecture import (
    build_wan5b_guess_class,
    detect_wan5b_vae_state_dict,
)
from .engine import build_wan5b_engine_class
from .i18n import t
from .utils import WAN5B_LATENT_CHANNELS, is_patched, mark_patched
from .vae_48ch import WanVAE48

logger = logging.getLogger("sd-forge-wan5b")


def apply_ti2v_first_frame_conditioning(
    latent: torch.Tensor,
    first_frame_latent: torch.Tensor | None,
    noise_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply Wan 2.2 TI2V-5B first-frame replacement conditioning without channel concat.

    Args:
        latent: Noisy 5D latent tensor `[B, 48, T, H, W]`.
        first_frame_latent: Clean normalized reference latent `[B_ref, 48, T_ref, H, W]`.
        noise_mask: Optional binary/continuous mask `[B_m, 1, T, H, W]` where `0.0` marks
            clean locked frames and `1.0` marks denoised frames.
    """
    if first_frame_latent is None:
        return latent

    ref = first_frame_latent.to(device=latent.device, dtype=latent.dtype)
    if ref.shape[0] != latent.shape[0]:
        if ref.shape[0] == 1:
            ref = ref.expand(latent.shape[0], -1, -1, -1, -1)
        else:
            ref = ref[: latent.shape[0]]

    if noise_mask is not None:
        mask = noise_mask.to(device=latent.device, dtype=latent.dtype)
        if mask.shape[0] != latent.shape[0]:
            if mask.shape[0] == 1:
                mask = mask.expand(latent.shape[0], -1, -1, -1, -1)
            else:
                mask = mask[: latent.shape[0]]
        t_common = min(latent.shape[2], ref.shape[2], mask.shape[2])
        out = latent.clone()
        out[:, :, :t_common] = (
            latent[:, :, :t_common] * mask[:, :, :t_common]
            + ref[:, :, :t_common] * (1.0 - mask[:, :, :t_common])
        )
        return out

    t_ref = min(latent.shape[2], ref.shape[2])
    out = latent.clone()
    out[:, :, :t_ref] = ref[:, :, :t_ref]
    return out


def build_ti2v_per_frame_timestep(
    timestep: torch.Tensor,
    num_frames: int,
    noise_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Construct per-frame timestep tensor `[B, T]` for Wan 2.2 TI2V-5B.

    Locked frames (`noise_mask == 0`) receive timestep `0`, while generated frames receive
    the active diffusion `timestep`. Forge Neo's `WanModel.forward_orig` natively supports
    2D `[B, T]` timesteps via `repeat_e`.
    """
    if noise_mask is None or num_frames <= 1:
        return timestep

    # Average mask spatially per frame -> [B_m, T]
    mask = noise_mask.to(device=timestep.device, dtype=timestep.dtype)
    frame_mask = mask.mean(dim=(1, 3, 4))[:, :num_frames]
    if torch.all(frame_mask >= 1.0 - 1e-6):
        return timestep

    bs = timestep.shape[0]
    if frame_mask.shape[0] == 1 and bs > 1:
        frame_mask = frame_mask.expand(bs, -1)
    elif frame_mask.shape[0] != bs:
        frame_mask = frame_mask[:bs]

    if timestep.ndim == 1:
        t_expanded = timestep.unsqueeze(1).expand(bs, num_frames)
    elif timestep.ndim == 2 and timestep.shape[1] == 1:
        t_expanded = timestep.expand(bs, num_frames)
    else:
        t_expanded = timestep[:, :num_frames]

    return t_expanded * frame_mask


def align_noise_to_latent(noise: torch.Tensor, latent: torch.Tensor) -> torch.Tensor:
    """Align random noise tensor shape to `latent.shape` when Forge's `opt_f=8` oversizes noise.

    Slicing an oversized i.i.d. N(0, 1) tensor preserves both unit-variance Gaussian statistics
    and seed reproducibility.
    """
    if noise.shape == latent.shape:
        return noise
    if noise.ndim == latent.ndim and all(n >= l for n, l in zip(noise.shape, latent.shape)):
        slices = tuple(slice(0, s) for s in latent.shape)
        return noise[slices].contiguous()
    return torch.randn(latent.shape, device=noise.device, dtype=noise.dtype)


def _patch_model_list() -> type:
    from huggingface_guess import model_list

    if hasattr(model_list, "WAN22_TI2V_5B"):
        wan5b_cls = model_list.WAN22_TI2V_5B
    else:
        wan5b_cls = build_wan5b_guess_class(model_list.WAN21_T2V)
        model_list.WAN22_TI2V_5B = wan5b_cls

    if wan5b_cls not in model_list.models:
        try:
            wan21_idx = model_list.models.index(model_list.WAN21_T2V)
            model_list.models.insert(wan21_idx, wan5b_cls)
        except ValueError:
            model_list.models.insert(0, wan5b_cls)
        logger.info(t("log.model_list_registered"))

    return wan5b_cls


def _patch_loader(wan5b_guess_cls: type) -> None:
    from transformers.modeling_utils import no_init_weights

    from backend import loader, memory_management
    from backend.operations import using_forge_operations
    from backend.state_dict import load_state_dict

    # 1. Wrap load_huggingface_component to route 48ch AutoencoderKLWan to WanVAE48
    if not is_patched(loader.load_huggingface_component):
        orig_load_component = loader.load_huggingface_component

        @wraps(orig_load_component)
        def _wan5b_load_huggingface_component(guess, component_name, lib_name, cls_name, repo_path, state_dict):
            if (
                lib_name in ("transformers", "diffusers")
                and cls_name == "AutoencoderKLWan"
                and isinstance(state_dict, dict)
                and len(state_dict) > 16
                and (isinstance(guess, wan5b_guess_cls) or detect_wan5b_vae_state_dict(state_dict))
            ):
                logger.info(t("log.loading_vae48"))
                dtype = memory_management.vae_dtype(allowed_dtypes=[torch.bfloat16, torch.float16, torch.float32])
                with no_init_weights():
                    with using_forge_operations(device=memory_management.cpu, dtype=dtype, extra_dtype="vae"):
                        model = WanVAE48(
                            dim=160,
                            dec_dim=256,
                            z_dim=WAN5B_LATENT_CHANNELS,
                            dim_mult=[1, 2, 4, 4],
                            num_res_blocks=2,
                            attn_scales=[],
                            temperal_downsample=[False, True, True],
                            dropout=0.0,
                            image_channels=3,
                            patch_size=2,
                            temporal_kernel=3,
                        )
                load_state_dict(model, state_dict)
                return model

            return orig_load_component(guess, component_name, lib_name, cls_name, repo_path, state_dict)

        mark_patched(_wan5b_load_huggingface_component)
        loader.load_huggingface_component = _wan5b_load_huggingface_component

    # 2. Register independent Wan5B engine in loader.possible_models
    wan5b_engine_cls = build_wan5b_engine_class(wan5b_guess_cls)
    if not any(getattr(m, "__name__", "") == "Wan5B" for m in loader.possible_models):
        loader.possible_models = (wan5b_engine_cls, *loader.possible_models)
        logger.info(t("log.engine_registered"))


def _patch_dynamic_args() -> None:
    from backend.args import dynamic_args

    if not hasattr(dynamic_args, "wan5b"):
        dynamic_args.wan5b = False
    if not hasattr(dynamic_args, "wan5b_first_frame_latent"):
        dynamic_args.wan5b_first_frame_latent = None
    if not hasattr(dynamic_args, "wan5b_noise_mask"):
        dynamic_args.wan5b_noise_mask = None
    if not hasattr(dynamic_args, "wan5b_lock_first_frame"):
        dynamic_args.wan5b_lock_first_frame = True

    if not is_patched(dynamic_args.reset):
        orig_reset = dynamic_args.reset

        @classmethod
        def _wan5b_reset(cls):
            orig_reset()
            if getattr(cls, "loading_refiner", False):
                return
            cls.wan5b = False
            cls.wan5b_first_frame_latent = None
            cls.wan5b_noise_mask = None

        mark_patched(_wan5b_reset.__func__)
        dynamic_args.reset = _wan5b_reset


def _patch_wan_model_forward() -> None:
    from backend.args import dynamic_args
    from backend.nn.wan import WanModel

    if is_patched(WanModel.forward):
        return

    orig_forward = WanModel.forward

    @wraps(orig_forward)
    def _wan5b_forward(self, x, timestep, context, clip_fea=None, time_dim_concat=None, transformer_options={}, **kwargs):
        first_frame = getattr(dynamic_args, "wan5b_first_frame_latent", None)
        noise_mask = getattr(dynamic_args, "wan5b_noise_mask", None)
        lock_enabled = getattr(dynamic_args, "wan5b_lock_first_frame", True)

        if self.in_dim == WAN5B_LATENT_CHANNELS and lock_enabled and first_frame is not None:
            x = apply_ti2v_first_frame_conditioning(x, first_frame, noise_mask=noise_mask)
            timestep = build_ti2v_per_frame_timestep(timestep, x.shape[2], noise_mask=noise_mask)

        return orig_forward(
            self,
            x,
            timestep,
            context,
            clip_fea=clip_fea,
            time_dim_concat=time_dim_concat,
            transformer_options=transformer_options,
            **kwargs,
        )

    mark_patched(_wan5b_forward)
    WanModel.forward = _wan5b_forward
    logger.info(t("log.forward_hooked"))


def _patch_kdiffusion_sample_img2img() -> None:
    try:
        from modules.sd_samplers_kdiffusion import KDiffusionSampler
    except Exception:
        return

    if is_patched(KDiffusionSampler.sample_img2img):
        return

    orig_sample_img2img = KDiffusionSampler.sample_img2img

    @wraps(orig_sample_img2img)
    def _wan5b_sample_img2img(self, p, x, noise, conditioning, unconditional_conditioning, steps=None, image_conditioning=None):
        from backend.args import dynamic_args

        sd_model = getattr(p, "sd_model", None)
        is_wan5b = getattr(sd_model, "is_wan5b", False)
        if is_wan5b and isinstance(x, torch.Tensor) and isinstance(noise, torch.Tensor):
            if noise.shape != x.shape:
                noise = align_noise_to_latent(noise, x)
        samples = orig_sample_img2img(
            self,
            p,
            x,
            noise,
            conditioning,
            unconditional_conditioning,
            steps=steps,
            image_conditioning=image_conditioning,
        )
        # K-Diffusion does not apply noise_mask to frame 0 of the sampler state, so frame 0
        # remains untouched noise unless locked back to the clean first-frame latent before VAE decode.
        if (
            is_wan5b
            and isinstance(samples, torch.Tensor)
            and getattr(dynamic_args, "wan5b_lock_first_frame", True)
            and getattr(dynamic_args, "wan5b_first_frame_latent", None) is not None
        ):
            samples = apply_ti2v_first_frame_conditioning(
                samples,
                dynamic_args.wan5b_first_frame_latent,
                noise_mask=getattr(dynamic_args, "wan5b_noise_mask", None),
            )
        return samples

    mark_patched(_wan5b_sample_img2img)
    KDiffusionSampler.sample_img2img = _wan5b_sample_img2img


def register_wan5b_to_forge() -> dict[str, Any]:
    """Idempotently register the independent `WAN_5B` pipeline into Forge Neo."""
    wan5b_guess_cls = _patch_model_list()
    _patch_dynamic_args()
    _patch_loader(wan5b_guess_cls)
    _patch_wan_model_forward()
    _patch_kdiffusion_sample_img2img()
    return {"guess_cls": wan5b_guess_cls}
