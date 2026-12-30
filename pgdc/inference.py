"""Preprocessing and the original PGDC text, automatic and exemplar paths."""
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.ops import nms

from .network import PGDC
from .text import Queries


WEIGHTS = Path(__file__).resolve().parents[1] / "weights"


@dataclass
class Geometry:
    height: int
    width: int
    resized_h: int
    resized_w: int
    top: int
    left: int

    def restore(self, detections):
        boxes = detections.cpu().clone()
        boxes[:, 0:4:2] = ((boxes[:, 0:4:2] - self.left) / (self.resized_w / self.width)).clamp(0, self.width)
        boxes[:, 1:4:2] = ((boxes[:, 1:4:2] - self.top) / (self.resized_h / self.height)).clamp(0, self.height)
        return boxes

    def prompts(self, boxes):
        # Reproduce the original normalized center/size round trip for FSC exemplars.
        xy = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        scale = np.array([self.width, self.height], np.float32)
        lo, hi = xy[:, :2] / scale, xy[:, 2:] / scale
        center, half = (lo + hi) / 2, (hi - lo) / 2
        xy = np.column_stack((center - half, center + half))
        xy[:, 0::2] = xy[:, 0::2] * self.resized_w + self.left
        xy[:, 1::2] = xy[:, 1::2] * self.resized_h + self.top
        return torch.from_numpy(xy)


def prepare(image, shape=(640, 640)):
    """Resize the long side to 640 and center the image on a gray canvas."""
    h, w = image.shape[:2]
    ratio = 640 / max(h, w)
    rh, rw = min(640, math.ceil(h * ratio)), min(640, math.ceil(w * ratio))
    image = cv2.resize(image, (rw, rh), interpolation=cv2.INTER_LINEAR)
    dh, dw = shape[0] - rh, shape[1] - rw
    top, left = dh // 2, dw // 2
    padded = cv2.copyMakeBorder(image, top, dh - top, left, dw - left, cv2.BORDER_CONSTANT, value=(114,) * 3)
    pixels = torch.from_numpy(np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1)))
    return pixels, Geometry(h, w, rh, rw, top, left)


def suppress(raw, threshold):
    """Single-query NMS. Return rows of x1, y1, x2, y2 and confidence."""
    out = []
    for row in raw.transpose(1, 2):
        center, size, score = row[row[:, 4] > threshold].split((2, 2, 1), 1)
        half = size / 2
        boxes = torch.cat((center - half, center + half), 1)
        keep = nms(boxes, score[:, 0], .70)[:5000]
        out.append(torch.cat((boxes[keep], score[keep]), 1))
    return out


def union_mask(boxes, shape):
    """Three xyxy exemplars form one binary prompt on the stride-8 grid."""
    x1, y1, x2, y2 = (boxes[:3, :4] / 8).unbind(1)
    x = torch.arange(shape[1] // 8, device=boxes.device)[None, None, :]
    y = torch.arange(shape[0] // 8, device=boxes.device)[None, :, None]
    inside = (x >= x1[:, None, None]) & (x < x2[:, None, None])
    inside = inside & (y >= y1[:, None, None]) & (y < y2[:, None, None])
    return inside.any(0, keepdim=True).float()


class Predictor:
    def __init__(self, device="cpu", weights=WEIGHTS):
        self.device = torch.device(device)
        self.model = PGDC(Path(weights)).to(self.device)
        self.queries = Queries(Path(weights))

    @torch.inference_mode()
    def predict(self, pixels, phrases, modes=("twopass",), exemplars=None, conf=.30):
        """One query per image. Boxes and exemplars share the padded input coordinates."""
        images = pixels.to(self.device).float() / 255
        text = self.queries(phrases).to(self.device)
        result = {}
        if "text" in modes or "twopass" in modes:
            raw = self.model(images, text)
            if "text" in modes:
                result["text"] = suppress(raw, conf)
            if "twopass" in modes:
                first = suppress(raw, .001)
                masks = torch.stack([union_mask(p, images.shape[-2:]) for p in first])
                valid = masks.flatten(1).any(1)
                # If an image yields no usable prompt, keep its Pass 1 predictions.
                final = first.copy()
                if valid.any():
                    idx = valid.nonzero().flatten()
                    second = self.model(images[idx], text[idx], masks[idx])
                    for i, pred in zip(idx.tolist(), suppress(second, conf)):
                        final[i] = pred
                result.update(twopass=final, first=first, fallback=(~valid).tolist())
        if "exemplar" in modes:
            masks = torch.stack([union_mask(x, images.shape[-2:]) for x in exemplars]).to(self.device)
            if not masks.flatten(1).any(1).all():
                raise ValueError("The supplied boxes must cover at least one stride-8 cell per image.")
            result["exemplar"] = suppress(self.model(images, text, masks), conf)
        return result
