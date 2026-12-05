from skp.configs._ich_auxiliary_common import configure
from skp.toolbox.ich_rect_teachers import WORK, config


def student_config(family):
    cfg = configure(config(family))
    cfg.task = "ich_rect_auxiliary"
    cfg.dataset = "rsna_ich_rect_pseudolabel"
    cfg.pseudolabel_dir = str(WORK / "pseudolabels")
    cfg.pseudolabel_supplement_dir = None
    cfg.auxiliary_region = "hu_teacher_union"
    cfg.auxiliary_outside_roi_weight = 0.25
    return cfg
