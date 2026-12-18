"""
diff_encoder.py — frozen 인코더까지 gradient가 흐르는 전처리 경로 (feature 손실용).

추출 파이프라인(extraction_3ch)은 윈도우 → uint8 PIL → 인코더별 processor(resize·crop·normalize)를 거치는데,
PIL·numpy 단계에서 gradient가 끊긴다. 여기서는 같은 계산을 torch 연산으로 다시 쓴다:
  proxy(B,1,H,W) → 음수 clip → HU → 3 윈도우 [0,1] → 1/255 양자화(straight-through)
  → resize(antialias) → [0,1] clip → (center crop) → normalize → 인코더 → pooled 임베딩
PIL resize와 torch interpolate는 값이 조금 다르므로, 학습 전에 반드시 train_unet.py --check_encoder 로
"기준 영상을 이 경로에 넣은 임베딩"과 "저장된 E_f"의 코사인을 확인할 것 (0.99 이상이어야 함).

지원: medsiglip · siglip (vision_model.pooler_output), dinov2 (pooler_output), resnet50 · densenet121 (GAP).
인코더 가중치는 float32로 올리고 requires_grad=False, eval 고정. 메모리는 autocast(bfloat16)로 줄인다.
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from extraction_3ch.windowing import DEFAULT_WINDOWS, HU_MIN, HU_RANGE, parse_windows  # noqa: E402

_PIL_MODE = {0: "nearest", 2: "bilinear", 3: "bicubic"}
_DEFAULT_ID = {"medsiglip": "google/medsiglip-448", "siglip": "google/siglip-so400m-patch14-384",
               "dinov2": "facebook/dinov2-large"}


def _get(d, k):
    """processor의 size가 dict일 때와 SizeDict 객체일 때 모두 처리."""
    return d.get(k) if isinstance(d, dict) else getattr(d, k, None)


def window_stack(proxy, windows=None, quantize=True):
    """(B,1,H,W) proxy → (B,3,H,W) [0,1]. make_window_stack + uint8 변환과 같은 계산."""
    windows = windows or DEFAULT_WINDOWS
    hu = proxy.clamp(min=0.0) * HU_RANGE + HU_MIN
    ch = [((hu - (l - w / 2.0)) / max(w, 1e-6)).clamp(0.0, 1.0) for (l, w) in windows]
    while len(ch) < 3:
        ch.append(ch[-1])
    x = torch.cat(ch[:3], dim=1)
    if quantize:                                   # window_to_pil 의 astype(uint8)은 내림. gradient는 그대로 통과
        x = x + (torch.floor(x * 255.0) / 255.0 - x).detach()
    return x


class DiffEncoder(nn.Module):
    def __init__(self, encoder, model_id=None, windows=None):
        super().__init__()
        self.windows = parse_windows(windows)
        enc = encoder.lower()
        self.kind = enc
        if enc in _DEFAULT_ID:
            from transformers import AutoImageProcessor, AutoModel
            mid = model_id or _DEFAULT_ID[enc]
            p = AutoImageProcessor.from_pretrained(mid)
            m = AutoModel.from_pretrained(mid, torch_dtype=torch.float32)
            self.net = m.vision_model if hasattr(m, "vision_model") else m
            se = _get(p.size, "shortest_edge")                 # 정사각 입력이라 shortest_edge = 한 변
            self.resize = (se, se) if se else (_get(p.size, "height"), _get(p.size, "width"))
            self.crop = None
            if getattr(p, "do_center_crop", False):
                self.crop = (_get(p.crop_size, "height"), _get(p.crop_size, "width"))
            self.mode = _PIL_MODE[int(p.resample)]
            mean, std = p.image_mean, p.image_std
        elif enc in ("resnet50", "densenet121"):
            from torchvision import models
            from extraction_3ch.backbone_cnn import _REGISTRY
            ctor, wcls, wmem, head, _ = _REGISTRY[enc]
            weights = getattr(getattr(models, wcls), wmem)
            m = getattr(models, ctor)(weights=weights)
            setattr(m, head, nn.Identity())
            self.net = m
            t = weights.transforms()
            self.resize = (t.resize_size[0],) * 2
            self.crop = (t.crop_size[0],) * 2
            self.mode = t.interpolation.value
            mean, std = t.mean, t.std
        else:
            raise ValueError(f"지원하지 않는 encoder: {encoder}")
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))
        self.net.eval()
        for q in self.net.parameters():
            q.requires_grad_(False)

    def train(self, mode=True):                    # 항상 eval (BatchNorm·dropout 고정)
        return super().train(False)

    def preprocess(self, proxy):
        x = window_stack(proxy, self.windows)
        if x.shape[-2:] != self.resize:
            kw = {} if self.mode == "nearest" else {"antialias": True, "align_corners": False}
            x = F.interpolate(x.float(), size=self.resize, mode=self.mode, **kw).clamp(0.0, 1.0)
        if self.crop is not None and self.crop != tuple(x.shape[-2:]):
            t = (x.shape[-2] - self.crop[0]) // 2
            l = (x.shape[-1] - self.crop[1]) // 2
            x = x[..., t:t + self.crop[0], l:l + self.crop[1]]
        return (x - self.mean) / self.std

    def forward(self, proxy):
        pv = self.preprocess(proxy)
        if self.kind in _DEFAULT_ID:
            return self.net(pixel_values=pv).pooler_output.float()
        return self.net(pv).float()
