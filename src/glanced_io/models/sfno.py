# Spherical Fourier Neural Operator, reduced from NVIDIA Modulus.
# Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES. Apache License 2.0.
# https://github.com/NVIDIA/physicsnemo

import torch
from torch import nn
from torch_harmonics import InverseRealSHT, RealSHT


def _pointwise(in_channels: int, hidden: int, out_channels: int, final_bias: bool) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, hidden, 1),
        nn.GELU(),
        nn.Conv2d(hidden, out_channels, 1, bias=final_bias),
    )


class SphericalConv(nn.Module):
    """Convolution on the sphere: transform, multiply per degree, transform back."""

    def __init__(self, forward_transform: RealSHT, inverse_transform: InverseRealSHT, channels: int):
        super().__init__()
        self.forward_transform = forward_transform
        self.inverse_transform = inverse_transform
        self.resamples = (forward_transform.nlat, forward_transform.nlon, forward_transform.grid) != (
            inverse_transform.nlat,
            inverse_transform.nlon,
            inverse_transform.grid,
        )
        scale = 1 / channels**2
        self.weight = nn.Parameter(scale * torch.randn(channels, channels, inverse_transform.lmax, 2))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        residual = x
        # The transforms have no bfloat16 kernels.
        with torch.autocast(x.device.type, enabled=False):
            modes = self.forward_transform(x.float())
            if self.resamples:
                residual = self.inverse_transform(modes.contiguous()).to(x.dtype)
            weight = torch.view_as_complex(self.weight.float())
            modes = torch.einsum("bixy,iox->boxy", modes, weight).contiguous()
            out = self.inverse_transform(modes)
        return (out + self.bias).to(x.dtype), residual


class Block(nn.Module):
    def __init__(self, forward_transform: RealSHT, inverse_transform: InverseRealSHT, channels: int):
        super().__init__()
        self.norm_in = nn.InstanceNorm2d(channels, eps=1e-6, affine=True)
        self.conv = SphericalConv(forward_transform, inverse_transform, channels)
        self.skip = nn.Conv2d(channels, channels, 1)
        self.norm_out = nn.InstanceNorm2d(channels, eps=1e-6, affine=True)
        self.mlp = _pointwise(channels, 2 * channels, channels, final_bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, residual = self.conv(self.norm_in(x))
        x = nn.functional.gelu(x + self.skip(residual))
        return self.mlp(self.norm_out(x)) + residual


class SFNO(nn.Module):
    def __init__(
        self,
        image_size: tuple[int, int],
        channels: int,
        embed_dim: int = 128,
        num_layers: int = 12,
        scale_factor: int = 2,
    ):
        super().__init__()
        height, width = (side // scale_factor for side in image_size)
        modes = {"lmax": height, "mmax": width // 2 + 1}
        inner = {"grid": "legendre-gauss", **modes}
        outer = {"grid": "equiangular", **modes}
        down = RealSHT(*image_size, **outer).float()
        up = InverseRealSHT(*image_size, **outer).float()
        to_modes = RealSHT(height, width, **inner).float()
        to_grid = InverseRealSHT(height, width, **inner).float()

        self.encoder = _pointwise(channels, embed_dim, embed_dim, final_bias=False)
        self.blocks = nn.Sequential(
            *(
                Block(
                    down if layer == 0 else to_modes,
                    up if layer == num_layers - 1 else to_grid,
                    embed_dim,
                )
                for layer in range(num_layers)
            )
        )
        self.decoder = _pointwise(embed_dim + channels, embed_dim, channels, final_bias=False)
        self.pos_embed = nn.Parameter(torch.zeros(1, embed_dim, *image_size))

        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Conv2d):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor, interval: torch.Tensor | None = None) -> torch.Tensor:
        """The model does not use ``interval``. It is there so all models share one signature."""
        hidden = self.blocks(self.encoder(x) + self.pos_embed)
        return self.decoder(torch.cat((hidden, x), dim=1)).to(x.dtype)
