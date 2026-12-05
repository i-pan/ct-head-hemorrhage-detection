"""Reuse a pretrained CoAtNet bias table for smaller rectangular feature maps."""

from functools import lru_cache

import torch
from torch import nn


@lru_cache(maxsize=16)
def _position_index(height, width, full_height, full_width, device):
    # Use offsets in the full table, shared by all attention blocks on this device.
    # A shape first seen during validation must remain usable by autograd.
    with torch.inference_mode(False):
        row_stride = 2 * full_width - 1
        positions = (
            torch.arange(height, device=device)[:, None] * row_stride
            + torch.arange(width, device=device)
        ).flatten()
        center = (full_height - 1) * row_stride + full_width - 1
        return positions[:, None] - positions[None, :] + center


class RectangularAttention(nn.Module):
    def __init__(self, attention):
        super().__init__()
        self.bias = attention.rel_pos
        if self.bias.prefix_tokens:
            raise ValueError("CoAtNet spatial bias requires zero prefix tokens")
        self.attention = attention
        self.attention.rel_pos = None

    def forward(self, x, shared_rel_pos=None):
        h, w = x.shape[-2:]
        full_h, full_w = self.bias.window_size
        if (h, w) == (full_h, full_w):
            bias = self.bias.get_bias()
        else:
            if h > full_h or w > full_w:
                raise ValueError("Feature map exceeds the pretrained bias canvas")
            table = self.bias.relative_position_bias_table
            index = _position_index(h, w, full_h, full_w, table.device)
            bias = table[index].permute(2, 0, 1).unsqueeze(0).contiguous()
        return self.attention(x, shared_rel_pos=bias)
