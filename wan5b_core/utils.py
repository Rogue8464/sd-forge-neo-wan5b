"""Utility helpers for Wan 2.2 TI2V-5B resolution alignment, shape math, and safe patching."""

from __future__ import annotations

import logging
from typing import Tuple

from .i18n import t

logger = logging.getLogger("sd-forge-wan5b")

# Wan 2.2 5B VAE spatial downscale is 16x; DiT patch_size is (1, 2, 2),
# so 32 is the native grid alignment (16 * 2) while 16 is the hard minimum for the VAE.
VAE_SPATIAL_DOWNSAMPLE = 16
DIT_NATIVE_ALIGNMENT = 32
VAE_TEMPORAL_DOWNSAMPLE = 4
WAN5B_LATENT_CHANNELS = 48


def align_dimension(value: int, multiple: int = DIT_NATIVE_ALIGNMENT, mode: str = "round") -> int:
    """Align a single spatial dimension to a positive multiple of `multiple`.

    Args:
        value: Original pixel dimension (height or width).
        multiple: Alignment divisor (16 for VAE minimum, 32 for VAE + DiT patch alignment).
        mode: One of ``"round"``, ``"floor"``, or ``"ceil"``.
    """
    if multiple <= 0:
        raise ValueError(f"multiple must be positive, got {multiple}")
    if value <= multiple:
        return multiple
    if mode == "floor":
        return (value // multiple) * multiple
    if mode == "ceil":
        return ((value + multiple - 1) // multiple) * multiple
    if mode == "round":
        return max(multiple, int(round(value / multiple)) * multiple)
    raise ValueError(f"Unsupported alignment mode: {mode!r}")


def align_resolution(
    width: int,
    height: int,
    multiple: int = DIT_NATIVE_ALIGNMENT,
    mode: str = "round",
) -> Tuple[int, int]:
    """Align `(width, height)` to multiples of `multiple` (default 32, minimum 16)."""
    return (
        align_dimension(width, multiple=multiple, mode=mode),
        align_dimension(height, multiple=multiple, mode=mode),
    )


def align_frame_count(frames: int) -> int:
    """Align frame count to `4k + 1` as required by Wan causal 3D VAE."""
    if frames <= 1:
        return 1
    return ((frames - 1) // VAE_TEMPORAL_DOWNSAMPLE) * VAE_TEMPORAL_DOWNSAMPLE + 1


def get_wan5b_latent_shape(
    batch_size: int,
    frames: int,
    height: int,
    width: int,
) -> Tuple[int, int, int, int, int]:
    """Compute the 5D latent tensor shape `[B, 48, T, H//16, W//16]` for Wan 2.2 5B."""
    if height % VAE_SPATIAL_DOWNSAMPLE != 0 or width % VAE_SPATIAL_DOWNSAMPLE != 0:
        raise ValueError(
            t(
                "err.resolution_not_divisible",
                height=height,
                width=width,
                divisor=VAE_SPATIAL_DOWNSAMPLE,
            )
        )
    if frames < 1:
        raise ValueError(t("err.invalid_frames", frames=frames))
    t_dim = (frames - 1) // VAE_TEMPORAL_DOWNSAMPLE + 1
    h = height // VAE_SPATIAL_DOWNSAMPLE
    w = width // VAE_SPATIAL_DOWNSAMPLE
    return (batch_size, WAN5B_LATENT_CHANNELS, t_dim, h, w)


def is_patched(obj: object, marker_attr: str = "_wan5b_patched") -> bool:
    """Return True if `obj` already carries the idempotent patch marker."""
    return bool(getattr(obj, marker_attr, False))


def mark_patched(obj: object, marker_attr: str = "_wan5b_patched") -> None:
    """Attach an idempotent marker attribute to a function or class."""
    setattr(obj, marker_attr, True)
