"""Pretrained CoAtNet-0 with the V7 rectangular crop and padding recipe."""

from skp.configs.rsna_ich_convnext_tiny_s16_head_crop576_rect import cfg as baseline

cfg = baseline.__deepcopy__()
cfg.backbone = "coatnet_0_rw_224.sw_in1k"
cfg.backbone_img_size = True
cfg.rectangular_attention = True
