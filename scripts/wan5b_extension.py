"""Forge Neo Extension entry point for Wan 2.2 TI2V-5B (`WAN_5B`)."""

from __future__ import annotations

import os
import sys

_EXT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _EXT_ROOT not in sys.path:
    sys.path.insert(0, _EXT_ROOT)

import gradio as gr
from modules import scripts, shared

from wan5b_core.architecture import WAN5BConfig
from wan5b_core.i18n import t
from wan5b_core.sampler_patch import register_wan5b_to_forge
from wan5b_core.utils import (
    VAE_SPATIAL_DOWNSAMPLE,
    WAN5B_LATENT_CHANNELS,
    align_resolution,
)


def _init_wan5b_extension() -> None:
    try:
        register_wan5b_to_forge()
        print(t("log.registered_ok"))
    except Exception as exc:
        print(t("log.registered_err", error=exc))


_init_wan5b_extension()


class Wan5BExtensionScript(scripts.Script):
    def title(self):
        return t("ui.script_title")

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def ui(self, is_img2img):
        with gr.Accordion(t("ui.accordion_title"), open=False):
            gr.Markdown(t("ui.description"))
            auto_align_res = gr.Checkbox(
                label=t("ui.auto_align_res"),
                value=True,
            )
            align_multiple = gr.Radio(
                label=t("ui.align_multiple"),
                choices=[32, 16],
                value=32,
            )
            auto_shift = gr.Checkbox(
                label=t("ui.auto_shift", shift=WAN5BConfig.sample_shift),
                value=True,
            )
            lock_first_frame = gr.Checkbox(
                label=t("ui.lock_first_frame"),
                value=True,
            )
        return [auto_align_res, align_multiple, auto_shift, lock_first_frame]

    def before_process(self, p, auto_align_res, align_multiple, auto_shift, lock_first_frame):
        sd_model = getattr(shared, "sd_model", None)
        if not getattr(sd_model, "is_wan5b", False):
            return

        # Ensure Forge Neo creates 48ch, H//16 x W//16 latents for both T2V and I2V
        # instead of 14B's default opt_f=8 (which causes 96 vs 48 I2V crashes and 4x oversized T2V decode).
        if hasattr(p, "opt_f"):
            p.opt_f = VAE_SPATIAL_DOWNSAMPLE
        if hasattr(p, "opt_C"):
            p.opt_C = WAN5B_LATENT_CHANNELS

        # Clear any stale I2V first-frame reference when running pure T2V (txt2img)
        if not getattr(p, "init_images", None):
            from backend.args import dynamic_args

            dynamic_args.wan5b_first_frame_latent = None
            dynamic_args.wan5b_noise_mask = None

    def process(self, p, auto_align_res, align_multiple, auto_shift, lock_first_frame):
        sd_model = getattr(shared, "sd_model", None)
        if not getattr(sd_model, "is_wan5b", False):
            return

        if hasattr(p, "opt_f"):
            p.opt_f = VAE_SPATIAL_DOWNSAMPLE
        if hasattr(p, "opt_C"):
            p.opt_C = WAN5B_LATENT_CHANNELS

        from backend.args import dynamic_args

        dynamic_args.wan5b_lock_first_frame = bool(lock_first_frame)

        if auto_align_res:
            multiple = int(align_multiple) if align_multiple else 32
            new_w, new_h = align_resolution(p.width, p.height, multiple=multiple)
            if (new_w, new_h) != (p.width, p.height):
                print(
                    t(
                        "log.res_aligned",
                        old_w=p.width,
                        old_h=p.height,
                        new_w=new_w,
                        new_h=new_h,
                        multiple=multiple,
                    )
                )
                p.width = new_w
                p.height = new_h

        if auto_shift and hasattr(sd_model, "set_shift"):
            sd_model.set_shift(WAN5BConfig.sample_shift, width=p.width, height=p.height)
