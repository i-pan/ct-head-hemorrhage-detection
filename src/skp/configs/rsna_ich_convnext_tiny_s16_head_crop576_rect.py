"""V7 head crops with randomly padded rectangular training canvases."""

from skp.configs.rsna_ich_convnext_tiny_s16_head_crop576 import cfg as baseline
from skp.toolbox.ich_paths import path

cfg = baseline.__deepcopy__()
cfg.annotations_file = str(path("ICH_SPLITS", "data/folds/rsna_ich_fixed_val_v7.csv"))
cfg.dataset = "rsna_ich_head_crop_rect"
cfg.task = "ich_rect_classification"
cfg.crop_microbatch_size = 16
