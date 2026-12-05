"""MobileNetV3 head cropper. Boxes are native pixel edges [x0,y0,x1,y1)."""

import cv2
import numpy as np
import timm
import torch

BACKBONE = "mobilenetv3_small_100.lamb_in1k"


def prepare_slice(image, slope=1.0, intercept=0.0):
    """Single native axial plane, 128 square, wide HU window encoded as uint8."""
    small = cv2.resize(
        image.astype(np.float32), (128, 128), interpolation=cv2.INTER_AREA
    )
    return np.rint(
        np.clip((small * slope + intercept + 1000.0) * (255.0 / 2000.0), 0, 255)
    ).astype(np.uint8)


def build_model(pretrained):
    model = timm.create_model(
        BACKBONE, pretrained=pretrained, in_chans=1, num_classes=4
    )
    head = model.get_classifier()
    with torch.no_grad():
        head.weight.zero_()
        head.bias.copy_(torch.logit(torch.tensor([0.1, 0.1, 0.8, 0.8])))
    return model


def predict_xywh(model, batch):
    return model(batch.float().div(127.5).sub(1)).sigmoid().float()


def corners(box):
    return torch.cat((box[..., :2], box[..., :2] + box[..., 2:]), dim=-1).clamp(0, 1)


def select_planes(length):
    if length < 1:
        raise ValueError("An ordered, nonempty series is required")
    return np.rint(np.linspace(0, length - 1, min(64, length))).astype(int)


def native_union(predictions, shape):
    h, w = shape
    low = predictions[:, :2].min(0) * [w, h]
    high = predictions[:, 2:].max(0) * [w, h]
    return np.clip(np.r_[np.floor(low), np.ceil(high)], 0, [w, h, w, h]).astype(int)


@torch.inference_mode()
def predict_series(model, hu_planes, device):
    """Return a single fixed crop for all slices of one common-grid axial HU stack."""
    indices = select_planes(len(hu_planes))
    shape = hu_planes[0].shape
    if len(shape) != 2 or any(plane.shape != shape for plane in hu_planes):
        raise ValueError("All planes must share a native grid")
    x = np.stack([prepare_slice(hu_planes[i]) for i in indices])
    model.eval()
    with torch.autocast(
        device_type=torch.device(device).type,
        dtype=torch.bfloat16,
        enabled=torch.device(device).type == "cuda",
    ):
        boxes = corners(predict_xywh(model, torch.from_numpy(x[:, None]).to(device)))
    return native_union(boxes.cpu().numpy(), shape)
