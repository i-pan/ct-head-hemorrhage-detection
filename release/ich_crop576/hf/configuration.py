from transformers import PretrainedConfig


class CroppedICHConfig(PretrainedConfig):
    model_type = "cropped_ich"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
