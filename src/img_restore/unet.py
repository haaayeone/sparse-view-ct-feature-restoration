"""
unet.py — sparse-view FBP 영상의 artifact 제거용 2D U-Net (이미지 도메인 비교군).

Thalhammer et al., Radiol. Artif. Intell. 2024 (같은 RSNA 2019 데이터, sparse-view 두개 CT)의 공개 코드
(github.com/J-3TO/Sparse-View-Cranial-CT-Reconstruction, models.py 의 U_Net, TensorFlow)를 층 단위로 PyTorch에 옮긴 것이다.
원 코드에 라이선스 표시가 없어 코드를 복사하지 않고 구조만 재구현했다. 원고에는 "구조를 따랐다"고 쓸 것.

  시작      : 3×3 conv + ReLU 4개, 64 채널                                            → x1 (H)
  내려가기 ×4: 2×2 stride-2 conv (c → 4c) → 1×1 conv (4c → 2c), 둘 다 활성 함수 없음
  인코더 1–3: 3×3 conv + ReLU 3개 (128, 256, 512)                                     → y1 (H/2), z1 (H/4), a1 (H/8)
  bottleneck: 3×3 conv + ReLU 6개 (1024) → 3×3 conv + ReLU (1024 → 2048)               (H/16)
  올라가기 ×4: 2×2 stride-2 transposed conv (활성 함수 없음), 같은 해상도의 인코더 출력과 더함(add)
  디코더 1–3: 3×3 conv + ReLU 2개 (c) → 3×3 conv + ReLU (c → 2c)    (c = 512, 256, 128)
  끝        : 3×3 conv + ReLU 2개 (64) → 3×3 conv (64 → 1, 활성 함수 없음)
  출력      : 입력 + 네트워크 출력 (residual learning). 정규화 층 없음.

입력 크기는 16의 배수 (256 → bottleneck 16×16). 파라미터 약 1억 1,130만 개 (base=64).
"""
import torch
import torch.nn as nn


def _convs(chs):
    """chs = [c0, c1, ...] → 3×3 conv + ReLU 를 차례로 (c0→c1, c1→c2, ...)."""
    layers = []
    for a, b in zip(chs[:-1], chs[1:]):
        layers += [nn.Conv2d(a, b, 3, padding=1), nn.ReLU(inplace=True)]
    return nn.Sequential(*layers)


def _down(c):
    return nn.Sequential(nn.Conv2d(c, 4 * c, 2, stride=2), nn.Conv2d(4 * c, 2 * c, 1))


class ArtifactUNet(nn.Module):
    """x: (B, 1, H, W) HU-proxy 스케일의 sparse-view FBP → 같은 크기의 복원 영상."""

    def __init__(self, base=64):
        super().__init__()
        c1, c2, c3, c4, c5 = base, base * 2, base * 4, base * 8, base * 16      # 64 128 256 512 1024
        self.stem = _convs([1, c1, c1, c1, c1])
        self.down1, self.enc1 = _down(c1), _convs([c2] * 4)
        self.down2, self.enc2 = _down(c2), _convs([c3] * 4)
        self.down3, self.enc3 = _down(c3), _convs([c4] * 4)
        self.down4, self.mid = _down(c4), _convs([c5] * 7 + [2 * c5])
        self.up3, self.dec3 = nn.ConvTranspose2d(2 * c5, c4, 2, stride=2), _convs([c4, c4, c4, 2 * c4])
        self.up2, self.dec2 = nn.ConvTranspose2d(2 * c4, c3, 2, stride=2), _convs([c3, c3, c3, 2 * c3])
        self.up1, self.dec1 = nn.ConvTranspose2d(2 * c3, c2, 2, stride=2), _convs([c2, c2, c2, 2 * c2])
        self.up0, self.tail = nn.ConvTranspose2d(2 * c2, c1, 2, stride=2), _convs([c1, c1, c1])
        self.out = nn.Conv2d(c1, 1, 3, padding=1)

    def forward(self, x):
        x1 = self.stem(x)
        y1 = self.enc1(self.down1(x1))
        z1 = self.enc2(self.down2(y1))
        a1 = self.enc3(self.down3(z1))
        h = self.mid(self.down4(a1))
        h = self.dec3(self.up3(h) + a1)
        h = self.dec2(self.up2(h) + z1)
        h = self.dec1(self.up1(h) + y1)
        h = self.tail(self.up0(h) + x1)
        return x + self.out(h)


def n_params(m):
    return sum(p.numel() for p in m.parameters())
