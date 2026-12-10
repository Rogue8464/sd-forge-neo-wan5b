"""48-channel Wan 2.2 VAE (WanVAE38) ported from ComfyUI `comfy/ldm/wan/vae2_2.py`
and adapted for SD WebUI Forge Neo (`ForgeOperations`, `ProcessLatent`, `ConfigMixin`).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from .architecture import WAN22_5B_LATENTS_MEAN, WAN22_5B_LATENTS_STD

try:
    from diffusers.configuration_utils import ConfigMixin, register_to_config
except ImportError:  # pragma: no cover - standalone test fallback

    class ConfigMixin:  # type: ignore[no-redef]
        config_name = "config.json"

        @classmethod
        def load_config(cls, *args, **kwargs):
            return {}

        @classmethod
        def from_config(cls, config):
            return cls(**config)

    def register_to_config(init):  # type: ignore[no-redef]
        return init


try:
    from backend.attention import attention_function_vae as _forge_attention_vae
except ImportError:  # pragma: no cover - standalone test fallback
    _forge_attention_vae = None

try:
    from backend.nn._vae import ProcessLatent
except ImportError:  # pragma: no cover - standalone test fallback

    class ProcessLatent:  # type: ignore[no-redef]
        pass


try:
    from backend.operations import ForgeOperations as ops
except ImportError:  # pragma: no cover - standalone test fallback
    ops = nn


CACHE_T = 2
STRIP_ELEMS = 2**24


def _attention_vae(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    if _forge_attention_vae is not None:
        return _forge_attention_vae(q, k, v)
    b, c, h, w = q.shape
    q_seq = q.reshape(b, 1, c, h * w).transpose(-2, -1)
    k_seq = k.reshape(b, 1, c, h * w).transpose(-2, -1)
    v_seq = v.reshape(b, 1, c, h * w).transpose(-2, -1)
    out = F.scaled_dot_product_attention(q_seq, k_seq, v_seq)
    return out.transpose(-2, -1).reshape(b, c, h, w)


def _torch_cat_if_needed(xl: list[torch.Tensor | None], dim: int) -> torch.Tensor | None:
    xl = [x for x in xl if x is not None and x.shape[dim] > 0]
    if len(xl) > 1:
        return torch.cat(xl, dim)
    if len(xl) == 1:
        return xl[0]
    return None


class CausalConv3d(ops.Conv3d):
    """Causal 3D convolution matching Forge Neo's `backend/nn/wan_vae.py`."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._padding = 2 * self.padding[0]
        self.padding = (0, self.padding[1], self.padding[2])

    def forward(self, x, cache_x=None, cache_list=None, cache_idx=None):
        if cache_list is not None:
            cache_x = cache_list[cache_idx]
            cache_list[cache_idx] = None

        if self._padding > 0:
            padding_needed = self._padding
            if cache_x is not None:
                cache_x = cache_x.to(x.device)
                padding_needed = max(0, padding_needed - cache_x.shape[2])
            if padding_needed > 0:
                padding_shape = list(x.shape)
                padding_shape[2] = padding_needed
                padding = torch.zeros(padding_shape, device=x.device, dtype=x.dtype)
                x = _torch_cat_if_needed([padding, cache_x, x], dim=2)
            elif cache_x is not None:
                x = _torch_cat_if_needed([cache_x, x], dim=2)
            del cache_x

        return super().forward(x)


class RMS_norm(nn.Module):
    def __init__(self, dim: int, channel_first: bool = True, images: bool = True, bias: bool = False):
        super().__init__()
        broadcastable_dims = (1, 1, 1) if not images else (1, 1)
        shape = (dim, *broadcastable_dims) if channel_first else (dim,)

        self.channel_first = channel_first
        self.scale = dim**0.5
        self.gamma = nn.Parameter(torch.ones(shape))
        self.bias = nn.Parameter(torch.zeros(shape)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.normalize(x, dim=(1 if self.channel_first else -1)) * self.scale * self.gamma.to(x)
        if self.bias is not None:
            out = out + self.bias.to(x)
        return out


class AttentionBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.norm = RMS_norm(dim)
        self.to_qkv = ops.Conv2d(dim, dim * 3, 1)
        self.proj = ops.Conv2d(dim, dim, 1)

    def forward(self, x: torch.Tensor, feat_cache=None, feat_idx=None) -> torch.Tensor:
        identity = x
        b, c, t, h, w = x.size()
        x = rearrange(x, "b c t h w -> (b t) c h w")
        x = self.norm(x)
        q, k, v = self.to_qkv(x).chunk(3, dim=1)
        x = _attention_vae(q, k, v)
        x = self.proj(x)
        x = rearrange(x, "(b t) c h w -> b c t h w", t=t)
        return x + identity


def strip_apply(fn, x: torch.Tensor, scale: int = 1, halo: int = 1, out: torch.Tensor | None = None) -> torch.Tensor:
    """Process spatial strips to bound cuDNN conv workspace for single-frame inputs."""
    n = -(-x.numel() * scale * scale // STRIP_ELEMS)
    if n <= 1 and out is None:
        return fn(x)
    add = out is not None
    size = x.shape[-2]
    step = -(-size // max(1, n))
    for a in range(0, size, step):
        b = min(size, a + step)
        lo = max(0, a - halo)
        y = fn(x.narrow(-2, lo, min(size, b + halo) - lo)).narrow(-2, (a - lo) * scale, (b - a) * scale)
        if x.device.type == "mps":
            torch.mps.synchronize()
        if out is None:
            out = y.new_empty(*y.shape[:-2], size * scale, y.shape[-1])
        dst = out.narrow(-2, a * scale, (b - a) * scale)
        if add:
            dst.add_(y)
        else:
            dst.copy_(y)
    return out


class Resample(nn.Module):
    def __init__(self, dim: int, mode: str, temporal_kernel: int = 3):
        assert mode in ("none", "upsample2d", "upsample3d", "downsample2d", "downsample3d")
        super().__init__()
        self.dim = dim
        self.mode = mode

        if mode == "upsample2d":
            self.resample = nn.Sequential(
                nn.Upsample(scale_factor=(2.0, 2.0), mode="nearest-exact"),
                ops.Conv2d(dim, dim, 3, padding=1),
            )
        elif mode == "upsample3d":
            self.resample = nn.Sequential(
                nn.Upsample(scale_factor=(2.0, 2.0), mode="nearest-exact"),
                ops.Conv2d(dim, dim, 3, padding=1),
            )
            self.time_conv = CausalConv3d(
                dim, dim * 2, (temporal_kernel, 1, 1), padding=(temporal_kernel // 2, 0, 0)
            )
        elif mode == "downsample2d":
            self.resample = nn.Sequential(
                nn.ZeroPad2d((0, 1, 0, 1)),
                ops.Conv2d(dim, dim, 3, stride=(2, 2)),
            )
        elif mode == "downsample3d":
            self.resample = nn.Sequential(
                nn.ZeroPad2d((0, 1, 0, 1)),
                ops.Conv2d(dim, dim, 3, stride=(2, 2)),
            )
            self.time_conv = CausalConv3d(
                dim, dim, (temporal_kernel, 1, 1), stride=(2, 1, 1), padding=(0, 0, 0)
            )
        else:
            self.resample = nn.Identity()

    def forward(self, x: torch.Tensor, feat_cache=None, feat_idx=None) -> torch.Tensor:
        if feat_idx is None:
            feat_idx = [0]
        b, c, t, h, w = x.size()
        if self.mode == "upsample3d":
            if feat_cache is not None:
                idx = feat_idx[0]
                if feat_cache[idx] is None:
                    feat_cache[idx] = "Rep"
                    feat_idx[0] += 1
                else:
                    cache_x = x[:, :, -CACHE_T:, :, :].clone()
                    if cache_x.shape[2] < 2 and feat_cache[idx] is not None and feat_cache[idx] != "Rep":
                        cache_x = torch.cat(
                            [feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device), cache_x],
                            dim=2,
                        )
                    if cache_x.shape[2] < 2 and feat_cache[idx] is not None and feat_cache[idx] == "Rep":
                        cache_x = torch.cat(
                            [torch.zeros_like(cache_x).to(cache_x.device), cache_x],
                            dim=2,
                        )
                    if feat_cache[idx] == "Rep":
                        x = self.time_conv(x)
                    else:
                        x = self.time_conv(x, feat_cache[idx])
                    feat_cache[idx] = cache_x
                    feat_idx[0] += 1
                    x = x.reshape(b, 2, c, t, h, w)
                    x = torch.stack((x[:, 0, :, :, :, :], x[:, 1, :, :, :, :]), 3)
                    x = x.reshape(b, c, t * 2, h, w)

        t = x.shape[2]
        x = rearrange(x, "b c t h w -> (b t) c h w")
        if feat_cache is None and self.mode in ("upsample2d", "upsample3d"):
            x = strip_apply(self.resample, x, scale=2)
        else:
            x = self.resample(x)
        x = rearrange(x, "(b t) c h w -> b c t h w", t=t)

        if self.mode == "downsample3d":
            if feat_cache is not None:
                idx = feat_idx[0]
                if feat_cache[idx] is None:
                    feat_cache[idx] = x.clone()
                    feat_idx[0] += 1
                else:
                    cache_x = x[:, :, -1:, :, :].clone()
                    x = self.time_conv(torch.cat([feat_cache[idx][:, :, -1:, :, :], x], 2))
                    feat_cache[idx] = cache_x
                    feat_idx[0] += 1
        return x


def conv3x3(in_dim: int, out_dim: int, temporal_kernel: int = 3) -> CausalConv3d:
    return CausalConv3d(in_dim, out_dim, (temporal_kernel, 3, 3), padding=(temporal_kernel // 2, 1, 1))


class ResidualBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.0, temporal_kernel: int = 3):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim

        self.residual = nn.Sequential(
            RMS_norm(in_dim, images=False),
            nn.SiLU(),
            conv3x3(in_dim, out_dim, temporal_kernel),
            RMS_norm(out_dim, images=False),
            nn.SiLU(),
            nn.Dropout(dropout),
            conv3x3(out_dim, out_dim, temporal_kernel),
        )
        self.shortcut = CausalConv3d(in_dim, out_dim, 1) if in_dim != out_dim else nn.Identity()

    def forward(self, x: torch.Tensor, feat_cache=None, feat_idx=None) -> torch.Tensor:
        if feat_idx is None:
            feat_idx = [0]
        if feat_cache is None:
            return strip_apply(lambda s: self.residual(s).add_(self.shortcut(s)), x, halo=2)
        old_x = x
        for layer in self.residual:
            if isinstance(layer, CausalConv3d) and feat_cache is not None:
                idx = feat_idx[0]
                cache_x = x[:, :, -CACHE_T:, :, :].clone()
                if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                    cache_x = torch.cat(
                        [feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device), cache_x],
                        dim=2,
                    )
                x = layer(x, cache_list=feat_cache, cache_idx=idx)
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
            else:
                x = layer(x)
        return x + self.shortcut(old_x)


def patchify(x: torch.Tensor, patch_size: int) -> torch.Tensor:
    if patch_size == 1:
        return x
    if x.dim() == 4:
        return rearrange(x, "b c (h q) (w r) -> b (c r q) h w", q=patch_size, r=patch_size)
    if x.dim() == 5:
        return rearrange(x, "b c f (h q) (w r) -> b (c r q) f h w", q=patch_size, r=patch_size)
    raise ValueError(f"Invalid input shape for patchify: {x.shape}")


def unpatchify(x: torch.Tensor, patch_size: int) -> torch.Tensor:
    if patch_size == 1:
        return x
    if x.dim() == 4:
        return rearrange(x, "b (c r q) h w -> b c (h q) (w r)", q=patch_size, r=patch_size)
    if x.dim() == 5:
        return rearrange(x, "b (c r q) f h w -> b c f (h q) (w r)", q=patch_size, r=patch_size)
    raise ValueError(f"Invalid input shape for unpatchify: {x.shape}")


class AvgDown3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, factor_t: int, factor_s: int = 1):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.factor_t = factor_t
        self.factor_s = factor_s
        self.factor = self.factor_t * self.factor_s * self.factor_s

        assert in_channels * self.factor % out_channels == 0
        self.group_size = in_channels * self.factor // out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pad_t = (self.factor_t - x.shape[2] % self.factor_t) % self.factor_t
        x = F.pad(x, (0, 0, 0, 0, pad_t, 0))
        b, c, t, h, w = x.shape
        x = x.view(
            b,
            c,
            t // self.factor_t,
            self.factor_t,
            h // self.factor_s,
            self.factor_s,
            w // self.factor_s,
            self.factor_s,
        )
        x = x.permute(0, 1, 3, 5, 7, 2, 4, 6).contiguous()
        x = x.view(
            b,
            self.out_channels,
            self.group_size,
            t // self.factor_t,
            h // self.factor_s,
            w // self.factor_s,
        )
        return x.mean(dim=2)


class DupUp3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, factor_t: int, factor_s: int = 1):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.factor_t = factor_t
        self.factor_s = factor_s
        self.factor = self.factor_t * self.factor_s * self.factor_s

        assert out_channels * self.factor % in_channels == 0
        self.repeats = out_channels * self.factor // in_channels

    def forward(self, x: torch.Tensor, first_chunk: bool = False) -> torch.Tensor:
        x = x.repeat_interleave(self.repeats, dim=1)
        x = x.view(
            x.size(0),
            self.out_channels,
            self.factor_t,
            self.factor_s,
            self.factor_s,
            x.size(2),
            x.size(3),
            x.size(4),
        )
        x = x.permute(0, 1, 5, 2, 6, 3, 7, 4).contiguous()
        x = x.view(
            x.size(0),
            self.out_channels,
            x.size(2) * self.factor_t,
            x.size(4) * self.factor_s,
            x.size(6) * self.factor_s,
        )
        if first_chunk:
            x = x[:, :, self.factor_t - 1 :, :, :]
        return x


class Down_ResidualBlock(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        dropout: float,
        mult: int,
        temperal_downsample: bool = False,
        down_flag: bool = False,
        temporal_kernel: int = 3,
    ):
        super().__init__()
        self.avg_shortcut = AvgDown3D(
            in_dim,
            out_dim,
            factor_t=2 if temperal_downsample else 1,
            factor_s=2 if down_flag else 1,
        )
        downsamples = []
        for _ in range(mult):
            downsamples.append(ResidualBlock(in_dim, out_dim, dropout, temporal_kernel=temporal_kernel))
            in_dim = out_dim
        if down_flag:
            mode = "downsample3d" if temperal_downsample else "downsample2d"
            downsamples.append(Resample(out_dim, mode=mode, temporal_kernel=temporal_kernel))
        self.downsamples = nn.Sequential(*downsamples)

    def forward(self, x: torch.Tensor, feat_cache=None, feat_idx=None) -> torch.Tensor:
        if feat_idx is None:
            feat_idx = [0]
        x_copy = x
        for module in self.downsamples:
            x = module(x, feat_cache, feat_idx)
        return x + self.avg_shortcut(x_copy)


class Up_ResidualBlock(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        dropout: float,
        mult: int,
        temperal_upsample: bool = False,
        up_flag: bool = False,
        temporal_kernel: int = 3,
    ):
        super().__init__()
        if up_flag:
            self.avg_shortcut = DupUp3D(
                in_dim,
                out_dim,
                factor_t=2 if temperal_upsample else 1,
                factor_s=2 if up_flag else 1,
            )
        else:
            self.avg_shortcut = None

        upsamples = []
        for _ in range(mult):
            upsamples.append(ResidualBlock(in_dim, out_dim, dropout, temporal_kernel=temporal_kernel))
            in_dim = out_dim
        if up_flag:
            mode = "upsample3d" if temperal_upsample else "upsample2d"
            upsamples.append(Resample(out_dim, mode=mode, temporal_kernel=temporal_kernel))
        self.upsamples = nn.Sequential(*upsamples)

    def forward(self, x: torch.Tensor, feat_cache=None, feat_idx=None, first_chunk: bool = False) -> torch.Tensor:
        if feat_idx is None:
            feat_idx = [0]
        x_main = x
        for module in self.upsamples:
            x_main = module(x_main, feat_cache, feat_idx)
        if self.avg_shortcut is not None:
            if feat_cache is None:
                return strip_apply(
                    lambda s: self.avg_shortcut(s, first_chunk),
                    x,
                    scale=self.avg_shortcut.factor_s,
                    halo=0,
                    out=x_main,
                )
            return x_main + self.avg_shortcut(x, first_chunk)
        return x_main


class Encoder3d(nn.Module):
    def __init__(
        self,
        dim: int = 160,
        z_dim: int = 96,
        dim_mult: list[int] | None = None,
        num_res_blocks: int = 2,
        attn_scales: list[float] | None = None,
        temperal_downsample: list[bool] | None = None,
        dropout: float = 0.0,
        in_channels: int = 12,
        temporal_kernel: int = 3,
    ):
        super().__init__()
        if dim_mult is None:
            dim_mult = [1, 2, 4, 4]
        if attn_scales is None:
            attn_scales = []
        if temperal_downsample is None:
            temperal_downsample = [False, True, True]

        self.dim = dim
        self.z_dim = z_dim
        self.dim_mult = dim_mult
        self.num_res_blocks = num_res_blocks
        self.attn_scales = attn_scales
        self.temperal_downsample = temperal_downsample

        dims = [dim * u for u in [1] + list(dim_mult)]
        self.conv1 = conv3x3(in_channels, dims[0], temporal_kernel)

        downsamples = []
        out_dim = dims[0]
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            t_down_flag = temperal_downsample[i] if i < len(temperal_downsample) else False
            downsamples.append(
                Down_ResidualBlock(
                    in_dim=in_dim,
                    out_dim=out_dim,
                    dropout=dropout,
                    mult=num_res_blocks,
                    temperal_downsample=t_down_flag,
                    down_flag=i != len(dim_mult) - 1,
                    temporal_kernel=temporal_kernel,
                )
            )
        self.downsamples = nn.Sequential(*downsamples)

        self.middle = nn.Sequential(
            ResidualBlock(out_dim, out_dim, dropout, temporal_kernel=temporal_kernel),
            AttentionBlock(out_dim),
            ResidualBlock(out_dim, out_dim, dropout, temporal_kernel=temporal_kernel),
        )

        self.head = nn.Sequential(
            RMS_norm(out_dim, images=False),
            nn.SiLU(),
            conv3x3(out_dim, z_dim, temporal_kernel),
        )

    def forward(self, x: torch.Tensor, feat_cache=None, feat_idx=None) -> torch.Tensor:
        if feat_idx is None:
            feat_idx = [0]

        if feat_cache is not None:
            idx = feat_idx[0]
            cache_x = x[:, :, -CACHE_T:, :, :].clone()
            if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                cache_x = torch.cat(
                    [feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device), cache_x],
                    dim=2,
                )
            x = self.conv1(x, feat_cache[idx])
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
        else:
            x = self.conv1(x)

        for layer in self.downsamples:
            x = layer(x, feat_cache, feat_idx) if feat_cache is not None else layer(x)

        for layer in self.middle:
            if isinstance(layer, ResidualBlock) and feat_cache is not None:
                x = layer(x, feat_cache, feat_idx)
            else:
                x = layer(x)

        for layer in self.head:
            if isinstance(layer, CausalConv3d) and feat_cache is not None:
                idx = feat_idx[0]
                cache_x = x[:, :, -CACHE_T:, :, :].clone()
                if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                    cache_x = torch.cat(
                        [feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device), cache_x],
                        dim=2,
                    )
                x = layer(x, feat_cache[idx])
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
            else:
                x = layer(x)

        return x


class Decoder3d(nn.Module):
    def __init__(
        self,
        dim: int = 256,
        z_dim: int = 48,
        dim_mult: list[int] | None = None,
        num_res_blocks: int = 2,
        attn_scales: list[float] | None = None,
        temperal_upsample: list[bool] | None = None,
        dropout: float = 0.0,
        out_channels: int = 12,
        temporal_kernel: int = 3,
    ):
        super().__init__()
        if dim_mult is None:
            dim_mult = [1, 2, 4, 4]
        if attn_scales is None:
            attn_scales = []
        if temperal_upsample is None:
            temperal_upsample = [True, True, False]

        self.dim = dim
        self.z_dim = z_dim
        self.dim_mult = dim_mult
        self.num_res_blocks = num_res_blocks
        self.attn_scales = attn_scales
        self.temperal_upsample = temperal_upsample

        dims = [dim * u for u in [dim_mult[-1]] + list(dim_mult[::-1])]
        self.conv1 = conv3x3(z_dim, dims[0], temporal_kernel)

        self.middle = nn.Sequential(
            ResidualBlock(dims[0], dims[0], dropout, temporal_kernel=temporal_kernel),
            AttentionBlock(dims[0]),
            ResidualBlock(dims[0], dims[0], dropout, temporal_kernel=temporal_kernel),
        )

        upsamples = []
        out_dim = dims[0]
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            t_up_flag = temperal_upsample[i] if i < len(temperal_upsample) else False
            upsamples.append(
                Up_ResidualBlock(
                    in_dim=in_dim,
                    out_dim=out_dim,
                    dropout=dropout,
                    mult=num_res_blocks + 1,
                    temperal_upsample=t_up_flag,
                    up_flag=i != len(dim_mult) - 1,
                    temporal_kernel=temporal_kernel,
                )
            )
        self.upsamples = nn.Sequential(*upsamples)

        self.head = nn.Sequential(
            RMS_norm(out_dim, images=False),
            nn.SiLU(),
            conv3x3(out_dim, out_channels, temporal_kernel),
        )

    def forward(self, x: torch.Tensor, feat_cache=None, feat_idx=None, first_chunk: bool = False) -> torch.Tensor:
        if feat_idx is None:
            feat_idx = [0]

        if feat_cache is not None:
            idx = feat_idx[0]
            cache_x = x[:, :, -CACHE_T:, :, :].clone()
            if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                cache_x = torch.cat(
                    [feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device), cache_x],
                    dim=2,
                )
            x = self.conv1(x, feat_cache[idx])
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
        else:
            x = self.conv1(x)

        for layer in self.middle:
            if isinstance(layer, ResidualBlock) and feat_cache is not None:
                x = layer(x, feat_cache, feat_idx)
            else:
                x = layer(x)

        for layer in self.upsamples:
            if feat_cache is not None:
                x = layer(x, feat_cache, feat_idx, first_chunk)
            else:
                x = layer(x, first_chunk=first_chunk)

        for layer in self.head:
            if isinstance(layer, CausalConv3d) and feat_cache is not None:
                idx = feat_idx[0]
                cache_x = x[:, :, -CACHE_T:, :, :].clone()
                if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                    cache_x = torch.cat(
                        [feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device), cache_x],
                        dim=2,
                    )
                x = layer(x, feat_cache[idx])
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
            else:
                x = layer(x)

        return x


def count_conv3d(model: nn.Module) -> int:
    return sum(1 for m in model.modules() if isinstance(m, CausalConv3d))


class WanVAE48(nn.Module, ProcessLatent, ConfigMixin):
    """Wan 2.2 TI2V-5B 48-channel causal 3D VAE (4x16x16 spatiotemporal compression)."""

    config_name = "config.json"

    @register_to_config
    def __init__(
        self,
        dim: int = 160,
        dec_dim: int = 256,
        z_dim: int = 48,
        dim_mult: list[int] | None = None,
        num_res_blocks: int = 2,
        attn_scales: list[float] | None = None,
        temperal_downsample: list[bool] | None = None,
        dropout: float = 0.0,
        image_channels: int = 3,
        patch_size: int = 2,
        temporal_kernel: int = 3,
    ):
        super().__init__()
        if dim_mult is None:
            dim_mult = [1, 2, 4, 4]
        if attn_scales is None:
            attn_scales = []
        if temperal_downsample is None:
            temperal_downsample = [False, True, True]

        self.dim = dim
        self.dec_dim = dec_dim
        self.z_dim = z_dim
        self.dim_mult = dim_mult
        self.num_res_blocks = num_res_blocks
        self.attn_scales = attn_scales
        self.temperal_downsample = temperal_downsample
        self.temperal_upsample = temperal_downsample[::-1]
        self.patch_size = patch_size
        self.spatial_scale = 8 * patch_size
        self.temporal_scale = 4
        self.scale_factor = 1.0

        self.register_buffer(
            "_latents_mean",
            torch.tensor(WAN22_5B_LATENTS_MEAN, dtype=torch.float32).view(1, len(WAN22_5B_LATENTS_MEAN), 1, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "_latents_std",
            torch.tensor(WAN22_5B_LATENTS_STD, dtype=torch.float32).view(1, len(WAN22_5B_LATENTS_STD), 1, 1, 1),
            persistent=False,
        )

        self.encoder = Encoder3d(
            dim=dim,
            z_dim=z_dim * 2,
            dim_mult=dim_mult,
            num_res_blocks=num_res_blocks,
            attn_scales=attn_scales,
            temperal_downsample=self.temperal_downsample,
            dropout=dropout,
            in_channels=image_channels * patch_size * patch_size,
            temporal_kernel=temporal_kernel,
        )
        self.conv1 = CausalConv3d(z_dim * 2, z_dim * 2, 1)
        self.conv2 = CausalConv3d(z_dim, z_dim, 1)
        self.decoder = Decoder3d(
            dim=dec_dim,
            z_dim=z_dim,
            dim_mult=dim_mult,
            num_res_blocks=num_res_blocks,
            attn_scales=attn_scales,
            temperal_upsample=self.temperal_upsample,
            dropout=dropout,
            out_channels=image_channels * patch_size * patch_size,
            temporal_kernel=temporal_kernel,
        )

    def _stats_for(self, latent: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        c = latent.shape[1]
        mean = self._latents_mean[:, :c].to(device=latent.device, dtype=latent.dtype)
        std = self._latents_std[:, :c].to(device=latent.device, dtype=latent.dtype)
        if latent.ndim == 4:
            mean = mean.squeeze(2)
            std = std.squeeze(2)
        return mean, std

    def process_in(self, latent: torch.Tensor) -> torch.Tensor:
        """Normalize raw VAE latent into diffusion model space."""
        mean, std = self._stats_for(latent)
        return (latent - mean) * self.scale_factor / std

    def process_out(self, latent: torch.Tensor) -> torch.Tensor:
        """Denormalize diffusion latent back into VAE space before decoding."""
        mean, std = self._stats_for(latent)
        return latent * std / self.scale_factor + mean

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode `[B, 3, F, H, W]` -> `[B, 48, (F-1)//4+1, H//16, W//16]` (or 4D single frame)."""
        if x.ndim == 4:
            x = patchify(x.unsqueeze(2), patch_size=self.patch_size)
            return self.conv1(self.encoder(x)).chunk(2, dim=1)[0].squeeze(2)

        x = patchify(x, patch_size=self.patch_size)
        t = x.shape[2]
        if t == 1:
            return self.conv1(self.encoder(x)).chunk(2, dim=1)[0]

        feat_map = [None] * count_conv3d(self.encoder)
        iter_ = 1 + (t - 1) // 4
        out = None
        for i in range(iter_):
            conv_idx = [0]
            if i == 0:
                out = self.encoder(x[:, :, :1, :, :], feat_cache=feat_map, feat_idx=conv_idx)
            else:
                out_ = self.encoder(
                    x[:, :, 1 + 4 * (i - 1) : 1 + 4 * i, :, :],
                    feat_cache=feat_map,
                    feat_idx=conv_idx,
                )
                out = torch.cat([out, out_], 2)
        mu, _ = self.conv1(out).chunk(2, dim=1)
        return mu

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode `[B, 48, T, H//16, W//16]` -> `[B, 3, (T-1)*4+1, H, W]` (or 4D single frame)."""
        if z.ndim == 4:
            out = self.decoder(self.conv2(z.unsqueeze(2)), first_chunk=True)
            return unpatchify(out, patch_size=self.patch_size).squeeze(2)

        iter_ = z.shape[2]
        x = self.conv2(z)
        if iter_ == 1:
            out = self.decoder(x, feat_cache=None, first_chunk=True)
            return unpatchify(out, patch_size=self.patch_size)

        feat_map = [None] * count_conv3d(self.decoder)
        out_chunks: list[torch.Tensor] = []
        for i in range(iter_):
            conv_idx = [0]
            chunk = self.decoder(
                x[:, :, i : i + 1, :, :],
                feat_cache=feat_map,
                feat_idx=conv_idx,
                first_chunk=(i == 0),
            )
            out_chunks.append(unpatchify(chunk, patch_size=self.patch_size))
        del feat_map
        return torch.cat(out_chunks, dim=2)
