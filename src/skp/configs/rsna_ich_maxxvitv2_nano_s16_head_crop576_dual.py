"""V7 MaxxViT-V2 Nano using the smallest fitting 576x480 or 576x576 canvas."""

from skp.configs.rsna_ich_convnext_tiny_s16_head_crop576_rect import cfg as baseline

cfg = baseline.__deepcopy__()
cfg.backbone = "maxxvitv2_nano_rw_256.sw_in1k"
cfg.backbone_img_size = True
cfg.maxxvit_grid_size = (9, 6)
cfg.crop_canvas_widths = (480, 576)
