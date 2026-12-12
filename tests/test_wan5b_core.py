"""Unit tests for sd-forge-neo-wan5b core modules (standalone, no Forge runtime required)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

EXT_ROOT = Path(__file__).resolve().parent.parent
if str(EXT_ROOT) not in sys.path:
    sys.path.insert(0, str(EXT_ROOT))

from wan5b_core.architecture import (
    WAN22_5B_LATENT_RGB_FACTORS,
    WAN22_5B_LATENTS_MEAN,
    WAN22_5B_LATENTS_STD,
    WAN5BConfig,
    Wan22LatentFormat,
    build_wan5b_guess_class,
    detect_wan5b_state_dict,
    detect_wan5b_vae_state_dict,
)
from wan5b_core.engine import (
    WAN5B_MAX_TILED_LATENT_SIZE,
    WAN5B_MAX_TILED_OVERLAP,
    call_engine_set_shift,
    configure_wan5b_vae_patcher,
)
from wan5b_core.i18n import (
    DEFAULT_LANG,
    get_language,
    load_locale,
    normalize_language,
    set_language,
    t,
)
from wan5b_core.sampler_patch import (
    align_noise_to_latent,
    apply_ti2v_first_frame_conditioning,
    build_ti2v_per_frame_timestep,
)
from wan5b_core.utils import (
    align_frame_count,
    align_resolution,
    get_wan5b_latent_shape,
)
from wan5b_core.vae_48ch import WanVAE48


class TestModelDetection:
    def test_detect_wan5b_dit_raw_and_prefixed(self):
        sd_raw = {"patch_embedding.weight": torch.empty(3072, 48, 1, 2, 2)}
        sd_prefixed = {"model.diffusion_model.patch_embedding.weight": torch.empty(3072, 48, 1, 2, 2)}
        assert detect_wan5b_state_dict(sd_raw) is True
        assert detect_wan5b_state_dict(sd_prefixed) is True

    def test_reject_wan14b_t2v_and_i2v(self):
        sd_14b_t2v = {"model.diffusion_model.patch_embedding.weight": torch.empty(5120, 16, 1, 2, 2)}
        sd_14b_i2v = {"model.diffusion_model.patch_embedding.weight": torch.empty(5120, 36, 1, 2, 2)}
        assert detect_wan5b_state_dict(sd_14b_t2v) is False
        assert detect_wan5b_state_dict(sd_14b_i2v) is False

    def test_detect_wan5b_vae_vs_14b_vae(self):
        sd_48ch = {"conv2.weight": torch.empty(48, 48, 1, 1, 1)}
        sd_48ch_enc = {"encoder.conv1.weight": torch.empty(160, 12, 3, 3, 3)}
        sd_16ch = {
            "conv2.weight": torch.empty(16, 16, 1, 1, 1),
            "encoder.conv1.weight": torch.empty(96, 3, 3, 3, 3),
        }
        assert detect_wan5b_vae_state_dict(sd_48ch) is True
        assert detect_wan5b_vae_state_dict(sd_48ch_enc) is True
        assert detect_wan5b_vae_state_dict(sd_16ch) is False

    def test_guess_class_matching_and_config_defaults(self):
        guess_cls = build_wan5b_guess_class()
        assert guess_cls.matches({"image_model": "wan2.1", "model_type": "t2v", "in_dim": 48}) is True
        assert guess_cls.matches({"image_model": "wan2.1", "model_type": "t2v", "in_dim": 16}) is False
        assert guess_cls.matches({"image_model": "wan2.1", "model_type": "i2v", "in_dim": 36}) is False

        instance = guess_cls({"image_model": "wan2.1", "model_type": "t2v", "in_dim": 48})
        assert instance.unet_config["dim"] == 3072
        assert instance.unet_config["ffn_dim"] == 14336
        assert instance.unet_config["num_heads"] == 24
        assert instance.unet_config["num_layers"] == 30
        assert instance.sampling_settings["shift"] == WAN5BConfig.sample_shift
        assert instance.latent_format.latent_channels == 48
        assert instance.latent_format.spacial_downscale_ratio == 16


class TestLatentFormatAndVAE48:
    def test_48ch_constants_and_roundtrip(self):
        assert len(WAN22_5B_LATENTS_MEAN) == 48
        assert len(WAN22_5B_LATENTS_STD) == 48
        assert len(WAN22_5B_LATENT_RGB_FACTORS) == 48

        fmt = Wan22LatentFormat()
        z5d = torch.randn(2, 48, 3, 4, 4)
        assert torch.allclose(fmt.process_out(fmt.process_in(z5d)), z5d, atol=1e-5)

        z4d = torch.randn(2, 48, 4, 4)
        assert torch.allclose(fmt.process_out(fmt.process_in(z4d)), z4d, atol=1e-5)

    @torch.inference_mode()
    def test_wan_vae48_5d_and_4d_shapes(self):
        # Use compact hidden dims (dim=8, dec_dim=8) with real z_dim=48 and patch_size=2
        # so the full 4x16x16 spatiotemporal compression path runs quickly on CPU.
        vae = WanVAE48(
            dim=8,
            dec_dim=8,
            z_dim=48,
            dim_mult=[1, 2, 2, 2],
            num_res_blocks=1,
            patch_size=2,
        )
        vae.eval()

        video = torch.randn(1, 3, 5, 32, 32)
        mu = vae.encode(video)
        assert mu.shape == (1, 48, 2, 2, 2)
        assert torch.allclose(vae.process_out(vae.process_in(mu)), mu, atol=1e-5)

        recon = vae.decode(mu)
        assert recon.shape == (1, 3, 5, 32, 32)

        image = torch.randn(1, 3, 32, 32)
        mu_img = vae.encode(image)
        assert mu_img.shape == (1, 48, 2, 2)
        recon_img = vae.decode(mu_img)
        assert recon_img.shape == (1, 3, 32, 32)

        # Single-frame 5D input should use low-VRAM feat_cache=None path cleanly
        single_frame_5d = torch.randn(1, 3, 1, 32, 32)
        mu_1f = vae.encode(single_frame_5d)
        assert mu_1f.shape == (1, 48, 1, 2, 2)
        recon_1f = vae.decode(mu_1f)
        assert recon_1f.shape == (1, 3, 1, 32, 32)

    def test_wan_vae48_temporal_downsample_key_layout(self):
        # Verify state_dict matches official wan2.2_5B_vae.safetensors layout:
        # temperal_downsample = [False, True, True], temperal_upsample = [True, True, False]
        vae = WanVAE48(dim=8, dec_dim=8, z_dim=48, dim_mult=[1, 2, 2, 2], num_res_blocks=2, patch_size=2)
        keys = set(vae.state_dict().keys())

        assert "encoder.downsamples.2.downsamples.2.time_conv.weight" in keys
        assert "decoder.upsamples.0.upsamples.3.time_conv.weight" in keys
        assert "encoder.downsamples.0.downsamples.2.time_conv.weight" not in keys
        assert "decoder.upsamples.2.upsamples.3.time_conv.weight" not in keys

    def test_configure_wan5b_vae_patcher_updates_ratios_and_caps_tiles(self):
        temporal_fn = lambda a: max(0, a * 4 - 3)
        captured = {}

        class DummyForgeVAE:
            latent_channels = 16
            output_channels = 12
            upscale_ratio = (temporal_fn, 8, 8)
            downscale_ratio = 8
            upscale_index_formula = (4, 8, 8)
            downscale_index_formula = (4, 8, 8)

            def decode_tiled_3d(self, samples, tile_t=999, tile_x=64, tile_y=64, overlap=(1, 16, 16)):
                captured.update(tile_t=tile_t, tile_x=tile_x, tile_y=tile_y, overlap=overlap)
                return samples

        vae = DummyForgeVAE()
        configure_wan5b_vae_patcher(vae)
        # Idempotent second call should not double-wrap
        configure_wan5b_vae_patcher(vae)

        assert vae.latent_channels == 48
        assert vae.output_channels == 3
        assert vae.upscale_ratio == (temporal_fn, 16, 16)
        assert vae.downscale_ratio == 16
        assert vae.upscale_index_formula == (4, 16, 16)
        assert vae.downscale_index_formula == (4, 16, 16)

        vae.decode_tiled_3d(torch.zeros(1), tile_t=64, tile_x=64, tile_y=64, overlap=(2, 16, 16))
        assert captured["tile_t"] == 64
        assert captured["tile_x"] == WAN5B_MAX_TILED_LATENT_SIZE
        assert captured["tile_y"] == WAN5B_MAX_TILED_LATENT_SIZE
        assert captured["overlap"] == (2, WAN5B_MAX_TILED_OVERLAP, WAN5B_MAX_TILED_OVERLAP)

    def test_call_engine_set_shift_compat_old_and_new_forge_neo(self):
        new_calls = []

        class NewForgeBase:
            def set_shift(self, shift: float, width: int, height: int) -> float:
                new_calls.append((shift, width, height))
                return shift

        old_calls = []

        class OldForgeBase:
            def set_shift(self, shift: float):
                old_calls.append(shift)
                return shift

        new_engine = NewForgeBase()
        assert call_engine_set_shift(new_engine, NewForgeBase, 5.0, width=768, height=512) == 5.0
        assert call_engine_set_shift(new_engine, NewForgeBase, 5.0) == 5.0
        assert new_calls == [(5.0, 768, 512), (5.0, 1280, 704)]

        old_engine = OldForgeBase()
        assert call_engine_set_shift(old_engine, OldForgeBase, 5.0, width=768, height=512) == 5.0
        assert old_calls == [5.0]


class TestUtilsAndTI2VConditioning:
    def test_resolution_and_latent_shape(self):
        assert align_resolution(700, 1275, multiple=32) == (704, 1280)
        assert align_resolution(500, 500, multiple=16) == (496, 496)
        assert align_frame_count(121) == 121
        assert align_frame_count(50) == 49
        assert get_wan5b_latent_shape(1, 121, 704, 1280) == (1, 48, 31, 44, 80)

        with pytest.raises(ValueError):
            get_wan5b_latent_shape(1, 49, 700, 1280)

    def test_ti2v_first_frame_conditioning_and_per_frame_timestep(self):
        latent = torch.randn(2, 48, 5, 4, 4)
        first_frame = torch.ones(1, 48, 5, 4, 4) * 3.5
        noise_mask = torch.ones(1, 1, 5, 4, 4)
        noise_mask[:, :, 0:1, :, :] = 0.0

        conditioned = apply_ti2v_first_frame_conditioning(latent, first_frame, noise_mask=noise_mask)
        assert torch.allclose(conditioned[:, :, 0:1], torch.full((2, 48, 1, 4, 4), 3.5))
        assert torch.allclose(conditioned[:, :, 1:], latent[:, :, 1:])

        ts = torch.tensor([500.0, 500.0])
        per_frame_ts = build_ti2v_per_frame_timestep(ts, num_frames=5, noise_mask=noise_mask)
        assert per_frame_ts.shape == (2, 5)
        assert torch.allclose(per_frame_ts[:, 0], torch.zeros(2))
        assert torch.allclose(per_frame_ts[:, 1:], torch.full((2, 4), 500.0))

    def test_align_noise_to_latent_fixes_opt_f_mismatch(self):
        # Simulates Forge Neo opt_f=8 noise [1, 48, 5, 64, 96] vs Wan5B init_latent [1, 48, 5, 32, 48]
        oversized_noise = torch.randn(1, 48, 5, 64, 96)
        init_latent = torch.zeros(1, 48, 5, 32, 48)
        aligned = align_noise_to_latent(oversized_noise, init_latent)
        assert aligned.shape == init_latent.shape
        assert torch.equal(aligned, oversized_noise[:, :, :5, :32, :48])

        # Exact match returns the same tensor object without copying
        matching_noise = torch.randn(1, 48, 5, 32, 48)
        assert align_noise_to_latent(matching_noise, init_latent) is matching_noise

    def test_post_sampling_first_frame_lock_preserves_generated_frames(self):
        # Simulates K-Diffusion returning untouched noise at frame 0 and denoised content at frames 1..4
        sampled = torch.randn(1, 48, 5, 4, 4)
        clean_first_frame = torch.zeros(1, 48, 5, 4, 4)
        clean_first_frame[:, :, 0:1] = 2.25
        noise_mask = torch.ones(1, 1, 5, 4, 4)
        noise_mask[:, :, 0:1] = 0.0

        locked = apply_ti2v_first_frame_conditioning(sampled, clean_first_frame, noise_mask=noise_mask)
        assert torch.allclose(locked[:, :, 0:1], clean_first_frame[:, :, 0:1])
        assert torch.equal(locked[:, :, 1:], sampled[:, :, 1:])


class TestI18nAndPreload:
    def test_locale_key_parity(self):
        en = load_locale("en")
        zh = load_locale("zh")
        assert len(en) > 0
        assert set(en.keys()) == set(zh.keys())

    def test_preload_registers_wan5b_lang_argument(self):
        import argparse
        import preload

        parser = argparse.ArgumentParser()
        preload.preload(parser)

        default_opts = parser.parse_args([])
        assert default_opts.wan5b_lang == "en"

        zh_opts = parser.parse_args(["--wan5b-lang", "zh"])
        assert zh_opts.wan5b_lang == "zh"

    def test_language_normalization_and_fallback(self, monkeypatch):
        set_language(None)
        monkeypatch.delenv("WAN5B_LANG", raising=False)
        monkeypatch.setattr(sys, "argv", ["webui.py"])

        assert get_language() == DEFAULT_LANG == "en"
        assert normalize_language("zh-TW") == "zh"
        assert normalize_language("zh_Hant") == "zh"
        assert normalize_language("EN-us") == "en"
        assert normalize_language("unknown-lang") == "en"

        # Env var fallback
        monkeypatch.setenv("WAN5B_LANG", "zh-TW")
        assert get_language() == "zh"

        # CLI argv takes precedence over env var
        monkeypatch.setattr(sys, "argv", ["webui.py", "--wan5b-lang", "en"])
        assert get_language() == "en"
        monkeypatch.setattr(sys, "argv", ["webui.py", "--wan5b-lang=zh"])
        assert get_language() == "zh"

        # Explicit override takes highest precedence
        set_language("en")
        assert get_language() == "en"
        set_language(None)

    def test_translations_format_in_both_languages(self):
        try:
            set_language("en")
            assert "Wan 2.2 5B" in t("ui.accordion_title")
            assert "5.0" in t("ui.auto_shift", shift=5.0)
            assert "700x1275 -> 704x1280" in t(
                "log.res_aligned", old_w=700, old_h=1275, new_w=704, new_h=1280, multiple=32
            )

            set_language("zh")
            assert "專屬設定" in t("ui.accordion_title")
            assert "5.0" in t("ui.auto_shift", shift=5.0)
            assert "對齊倍數=32" in t(
                "log.res_aligned", old_w=700, old_h=1275, new_w=704, new_h=1280, multiple=32
            )
            assert t("nonexistent.key") == "nonexistent.key"
        finally:
            set_language(None)

