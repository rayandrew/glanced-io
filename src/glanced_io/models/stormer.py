# Stormer, reduced from https://github.com/tung-nd/stormer
# MIT License. Copyright (c) 2024 Tung Nguyen.

import torch
import torch.nn.functional as F
from torch import nn


def sincos_embedding(positions: torch.Tensor, dim: int) -> torch.Tensor:
    frequencies = 10000 ** (-torch.arange(dim // 2, dtype=torch.float64) / (dim / 2))
    angles = positions.double().flatten()[:, None] * frequencies
    return torch.cat((angles.sin(), angles.cos()), dim=1)


def sincos_embedding_2d(height: int, width: int, dim: int) -> torch.Tensor:
    rows, columns = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    return torch.cat((sincos_embedding(columns, dim // 2), sincos_embedding(rows, dim // 2)), dim=1)


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


def _modulation(dim: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(nn.SiLU(), nn.Linear(dim, outputs * dim))


class WeatherEmbedding(nn.Module):
    """Embed the patches of each variable, then merge the variables with attention."""

    def __init__(self, channels: int, grid: tuple[int, int], patch_size: int, dim: int, num_heads: int):
        super().__init__()
        self.patches = nn.Conv2d(
            channels, channels * dim, kernel_size=patch_size, stride=patch_size, groups=channels
        )
        self.channel_embed = nn.Parameter(sincos_embedding(torch.arange(channels), dim).float()[None])
        self.channel_query = nn.Parameter(torch.zeros(1, 1, dim))
        self.channel_attention = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.pos_embed = nn.Parameter(sincos_embedding_2d(*grid, dim).float()[None])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels = x.shape[:2]
        x = self.patches(x).unflatten(1, (channels, -1)).flatten(3)
        x = x.transpose(2, 3) + self.channel_embed.unsqueeze(2) + self.pos_embed.unsqueeze(1)
        x = x.transpose(1, 2).flatten(0, 1).contiguous()
        merged, _ = self.channel_attention(self.channel_query.expand(len(x), -1, -1), x, x)
        return merged.squeeze(1).unflatten(0, (batch, -1))


class Attention(nn.Module):
    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q, k, v = self.qkv(x).unflatten(2, (3, self.num_heads, -1)).permute(2, 0, 3, 1, 4)
        return self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2))


class Block(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.attention = Attention(dim, num_heads)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(approximate="tanh"), nn.Linear(hidden, dim))
        self.modulation = _modulation(dim, 6)

    def forward(self, x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = self.modulation(condition).chunk(6, dim=1)
        x = x + gate_a.unsqueeze(1) * self.attention(modulate(self.norm(x), shift_a, scale_a))
        return x + gate_m.unsqueeze(1) * self.mlp(modulate(self.norm(x), shift_m, scale_m))


class Stormer(nn.Module):
    def __init__(
        self,
        image_size: tuple[int, int],
        channels: int,
        hidden_size: int = 1024,
        patch_size: int = 8,
        depth: int = 24,
        num_heads: int = 16,
        mlp_ratio: float = 4.0,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.padding = -image_size[0] % patch_size
        self.grid = ((image_size[0] + self.padding) // patch_size, image_size[1] // patch_size)
        self.embedding = WeatherEmbedding(channels, self.grid, patch_size, hidden_size, num_heads)
        self.embedding_norm = nn.LayerNorm(hidden_size)
        self.interval_embedding = nn.Linear(1, hidden_size)
        self.blocks = nn.ModuleList(Block(hidden_size, num_heads, mlp_ratio) for _ in range(depth))
        self.head = nn.Linear(hidden_size, patch_size**2 * channels)
        self.head_modulation = _modulation(hidden_size, 2)

        self.apply(self._init_weights)
        for layer in (self.head, self.head_modulation[-1], *(b.modulation[-1] for b in self.blocks)):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear | nn.Conv2d):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def _to_image(self, x: torch.Tensor) -> torch.Tensor:
        patch = self.patch_size
        x = x.unflatten(2, (patch, patch, -1)).unflatten(1, self.grid)
        return x.permute(0, 5, 1, 3, 2, 4).flatten(4).flatten(2, 3)

    def forward(self, x: torch.Tensor, interval: torch.Tensor) -> torch.Tensor:
        x = self.embedding_norm(self.embedding(F.pad(x, (0, 0, self.padding, 0))))
        condition = self.interval_embedding(interval.unsqueeze(-1))
        for block in self.blocks:
            x = block(x, condition)
        x = self.head(modulate(x, *self.head_modulation(condition).chunk(2, dim=1)))
        return self._to_image(x)[:, :, self.padding :]
