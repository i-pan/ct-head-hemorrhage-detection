from copy import deepcopy
from functools import partial

import pytest
import torch
from timm.layers.pos_embed_rel import RelPosBias
from timm.models.maxxvit import Attention2d

from skp.models.classification.coatnet_rect_attention import RectangularAttention


@pytest.mark.parametrize("shape", [(6, 6), (6, 4), (4, 6)])
def test_rect_attention_matches_fixed_shape_and_keeps_bias_trainable(shape):
    h, w = shape
    reference = Attention2d(8, dim_head=4, rel_pos_cls=partial(RelPosBias, (6, 6))).eval()
    model = RectangularAttention(deepcopy(reference)).eval()
    fixed = reference.rel_pos
    fixed.relative_position_index = fixed.relative_position_index.reshape(6, 6, 6, 6)[
        :h, :w, :h, :w
    ].reshape(-1)
    fixed.bias_shape = (h * w, h * w, 2)
    x = torch.randn(2, 8, h, w)
    with torch.inference_mode():
        torch.testing.assert_close(model(x), reference(x), rtol=0, atol=0)
    model(x).square().mean().backward()
    grad = model.bias.relative_position_bias_table.grad
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0
