"""Native-neighbor stage-one classifier with OOF head crops at 576 square."""

from skp.configs.rsna_ich_convnext_tiny_logitmax_s16_series_sampling import (
    cfg as baseline,
)
from skp.toolbox.ich_paths import path

cfg = baseline.__deepcopy__()
cfg.dataset = "rsna_ich_head_crop"
cfg.head_crop_manifest = str(
    path("ICH_HEAD_CROP_MANIFEST", "data/folds/rsna_ich_head_crop_oof.parquet")
)
cfg.image_height = cfg.image_width = 576
