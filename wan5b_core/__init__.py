"""sd-forge-neo-wan5b: Non-invasive Wan 2.2 TI2V-5B support for SD WebUI Forge Neo."""

from .architecture import (
    WAN22_5B_LATENT_RGB_FACTORS,
    WAN22_5B_LATENT_RGB_FACTORS_BIAS,
    WAN22_5B_LATENTS_MEAN,
    WAN22_5B_LATENTS_STD,
    WAN5BConfig,
    Wan22LatentFormat,
    detect_wan5b_state_dict,
    detect_wan5b_vae_state_dict,
)
from .i18n import get_language, set_language, t
from .utils import align_resolution, get_wan5b_latent_shape
from .vae_48ch import WanVAE48

__all__ = [
    "WAN5BConfig",
    "WAN22_5B_LATENTS_MEAN",
    "WAN22_5B_LATENTS_STD",
    "WAN22_5B_LATENT_RGB_FACTORS",
    "WAN22_5B_LATENT_RGB_FACTORS_BIAS",
    "Wan22LatentFormat",
    "WanVAE48",
    "align_resolution",
    "detect_wan5b_state_dict",
    "detect_wan5b_vae_state_dict",
    "get_language",
    "get_wan5b_latent_shape",
    "set_language",
    "t",
]
