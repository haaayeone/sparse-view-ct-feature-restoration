"""
train_unet.py — 이미지 도메인 복원기(U-Net) 학습. 손실만 바꿔 두 가지로 학습한다.

  --loss pixel    : MSE(U(x_sparse), x_ref)                      픽셀 손실 (Thalhammer et al. 2024 방식)
  --loss feature  : MSE(f(U(x_sparse)), E_f)                     frozen 인코더 f를 통과시킨 임베딩 손실
                    E_f = 저장된 기준(360 view) 임베딩. 프로브가 보는 것과 같은 표적이다.
  --loss window   : MSE(W(U(x_sparse)), W(x_ref)) + λ·픽셀 MSE    (2026-12-20 추가) W = 인코더 입력과 같은 3개 윈도우
                    (brain 40/80, subdural 80/200, bone 600/2800)를 적용한 [0,1] 영상. 표적은 여전히 기준 "영상"이고
                    인코더는 쓰지 않는다. 픽셀 손실은 전체 HU 범위에서 계산해 brain 윈도우가 범위의 2.6%뿐이라는
                    지적(검토의견 Major 4)에 답하는 비교군. λ(--lambda_pixel) 기본 1: 윈도우 밖으로 나간 화소에도
                    기울기가 흐르게 하는 보조 항이고, 윈도우 항이 훨씬 커서 학습은 윈도우 항이 주도한다.
                    체크포인트는 val 윈도우 MSE(EMA) 최소. curves.json 의 val_emb 칸에 윈도우 MSE가 들어간다.
같은 U-Net·같은 데이터·같은 레시피에서 손실만 다르므로, "이미지에서 고치느냐 임베딩에서 고치느냐"와
"픽셀을 맞추느냐 표현을 맞추느냐"를 분리해 볼 수 있다 (g = 임베딩 도메인 + 임베딩 손실).

레시피 (--recipe):
  matched (기본) : 주 방법 g(compare_restorers.py)에 맞춤. AdamW lr 1e-4, wd 1e-4, grad clip 1.0, AMP, EMA 0.999,
                   체크포인트는 EMA 가중치의 val 손실(자기 목적함수) 최소 → best.pt. 에폭 수만 다르다(기본 50).
                   ※ g는 200 에폭. U-Net은 계산량이 커서 50으로 두었고, val 곡선이 수렴했는지 로그로 확인해야 한다.
  original       : Thalhammer et al. 공개 코드(train_U_Net.ipynb, utils.py)의 설정. Adam(β 0.9/0.999, wd 0),
                   lr = 1e-4/(epoch), 75 에폭, 배치 32, 90° 단위 무작위 회전, grad clip·val 선택 없음(마지막 에폭 사용).
                   pixel 손실 전용. best.pt 에 마지막 에폭의 원래 가중치(EMA 아님)를 저장한다.
                   원 코드와 남는 차이: 원 코드는 512×512에서 256×256 패치를 무작위로 잘라 학습(여기는 256×256 전체),
                   손실이 제곱오차의 합(여기는 평균; Adam에서는 스케일 차이가 거의 영향 없음), ASTRA 재구성(여기는 scikit-image).
view 수마다 모델 하나.

입력: img_restore/make_pairs.py 가 만든 영상 쌍 (--pairs_dir).
출력 (--out_dir/<run>/, run = unet_pixel_nv6_s42 또는 unet_feature_<encoder>_nv6_s42):
  best.pt (EMA 가중치, 선택 에폭·val 값·인자), last.pt (이어서 학습용), log.txt, curves.json

실행 위치: 서버 (GPU, 저장소 루트, tmux).
Usage (서버):
  conda activate hayeon
  cd ~/hayeon/ich_cf_clean
  # 0) feature 손실 전에 전처리 경로 확인 (cos ≥ 0.99 인지)
  python img_restore/train_unet.py --loss feature --views 6 \
      --extract_config configs/medsiglip_after/extract_medsiglip_after_ref360.yaml --check_encoder 256
  # 1) 동작 확인 (수 분)
  python img_restore/train_unet.py --loss pixel --views 6 --epochs 1 --max_train 2000 --out_dir img_restore/runs_debug
  # 2) 본 학습
  python img_restore/train_unet.py --loss pixel --views 6 --seed 42
  python img_restore/train_unet.py --loss feature --views 6 --seed 42 --bs 16 \
      --extract_config configs/medsiglip_after/extract_medsiglip_after_ref360.yaml
  python img_restore/train_unet.py --loss window --views 6 --seed 42 --epochs 30      # 윈도우 손실 (run: unet_window_nv6_s42_lp1)
  끊기면 같은 명령으로 이어서 실행된다 (last.pt).
"""
import argparse
import json
import logging
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from diffusion import EMA            # noqa: E402
from utils import get_config         # noqa: E402
from unet import ArtifactUNet, n_params   # noqa: E402
from make_pairs import SCALE         # noqa: E402

logger = logging.getLogger("train_unet")


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


class PairDataset(Dataset):
    """(sparse, ref, E_f 또는 빈 텐서). 영상은 (1,H,W) float32 proxy 스케일."""

    def __init__(self, pairs_dir, split, views, ef_dir=None, max_n=0):
        p = Path(pairs_dir)
        self.ids = pd.read_csv(p / f"{split}_ids.csv")["slice_id"].tolist()
        self.x = np.load(p / f"{split}_nv{views}.u16.npy", mmap_mode="r")
        self.y = np.load(p / f"{split}_ref360.u16.npy", mmap_mode="r")
        assert len(self.ids) == len(self.x) == len(self.y)
        keep = np.arange(len(self.ids))
        fpath = p / f"{split}_failed.csv"
        if fpath.exists():                                   # 재구성에 실패한 슬라이스(0으로 채워짐) 제외
            bad = set(pd.read_csv(fpath)["slice_id"])
            keep = np.array([i for i in keep if self.ids[i] not in bad])
        if max_n and max_n < len(keep):
            keep = keep[:max_n]
        self.keep = keep
        self.ef_dir = Path(ef_dir) / split if ef_dir else None

    def __len__(self):
        return len(self.keep)

    def __getitem__(self, j):
        i = int(self.keep[j])
        x = torch.from_numpy(self.x[i].astype(np.float32) / SCALE)[None]
        y = torch.from_numpy(self.y[i].astype(np.float32) / SCALE)[None]
        if self.ef_dir is None:
            return x, y, torch.zeros(0)
        return x, y, torch.from_numpy(np.load(self.ef_dir / f"{self.ids[i]}.npy").astype(np.float32))


def loss_terms(unet, enc, x, y, ef, a):
    """반환: (학습 손실, 픽셀 MSE, 임베딩 MSE(feature) · 윈도우 MSE(window) · None(pixel))"""
    out = unet(x)
    pix = F.mse_loss(out.float(), y)
    if a.loss == "pixel":
        return pix, pix.detach(), None
    if a.loss == "window":                                   # 인코더가 보는 3-윈도우 영상에서의 MSE (양자화 없이)
        from diff_encoder import window_stack
        win = F.mse_loss(window_stack(out.float(), None, quantize=False), window_stack(y, None, quantize=False))
        return win + a.lambda_pixel * pix, pix.detach(), win.detach()
    emb = F.mse_loss(enc(out), ef)
    return emb + a.lambda_pixel * pix, pix.detach(), emb.detach()


@torch.no_grad()
def validate(unet, enc, loader, a, device):
    unet.eval()
    s_pix = s_emb = n = 0.0
    for x, y, ef in loader:
        x, y, ef = x.to(device), y.to(device), ef.to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.amp):
            _, pix, emb = loss_terms(unet, enc, x, y, ef, a)
        b = x.size(0)
        s_pix += pix.item() * b; n += b
        if emb is not None:
            s_emb += emb.item() * b
    unet.train()
    return s_pix / n, (s_emb / n if a.loss in ("feature", "window") else None)


@torch.no_grad()
def check_encoder(enc, ds, n, device, amp):
    """기준 영상을 미분 가능 경로에 넣은 임베딩 vs 저장된 E_f (PIL 경로). 경로 차이의 크기를 본다."""
    cs, rel = [], []
    for j in np.linspace(0, len(ds) - 1, min(n, len(ds))).astype(int):
        _, y, ef = ds[int(j)]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            e = enc(y[None].to(device))[0].float().cpu()
        cs.append(F.cosine_similarity(e, ef, dim=0).item())
        rel.append(((e - ef) ** 2).mean().item() / (ef ** 2).mean().item())
    cs = np.array(cs)
    print(f"[check_encoder] n={len(cs)}  cos(미분 경로, 저장된 E_f): 평균 {cs.mean():.4f}  최소 {cs.min():.4f}  "
          f"5% {np.percentile(cs, 5):.4f}   상대 MSE 평균 {np.mean(rel):.4e}")
    print("  → 평균 0.99 이상이면 진행. 낮으면 diff_encoder.py 의 resize·crop·normalize가 processor와 다른 것.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs_dir", default="img_pairs", help="make_pairs.py 의 --out_dir (영상 쌍 폴더)")
    ap.add_argument("--views", type=int, required=True)
    ap.add_argument("--loss", choices=["pixel", "feature", "window"], required=True)
    ap.add_argument("--extract_config", default=None,
                    help="feature 손실: 기준 추출 yaml (configs/<enc>/extract_*_ref360.yaml). encoder·model_id·windows·output_dir(E_f)를 읽음")
    ap.add_argument("--lambda_pixel", type=float, default=None,
                    help="feature·window 손실에 더할 픽셀 MSE 가중치 (기본: feature 0 = 순수 임베딩 손실, window 1)")
    ap.add_argument("--init_ckpt", default=None,
                    help="이 가중치(예: 픽셀 손실 U-Net의 best.pt)에서 시작. feature 손실만으로 무작위 초기화부터 학습하면 "
                         "출력이 윈도우 밖으로 나가 기울기가 0이 되는 문제가 있어 추가 (2026-12-15)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--recipe", choices=["matched", "original"], default="matched")
    ap.add_argument("--epochs", type=int, default=None, help="기본: matched 50, original 75")
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--base", type=int, default=64, help="U-Net 첫 채널 수 (논문 64)")
    ap.add_argument("--out_dir", default="img_restore/runs")
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--max_train", type=int, default=0, help="동작 확인용: 학습 슬라이스 수 제한")
    ap.add_argument("--no_amp", action="store_true")
    ap.add_argument("--check_encoder", type=int, default=0, help="N장으로 미분 경로와 저장된 E_f를 비교하고 끝냄")
    a = ap.parse_args()
    a.amp = not a.no_amp
    if a.lambda_pixel is None:
        a.lambda_pixel = 1.0 if a.loss == "window" else 0.0
    orig = a.recipe == "original"
    if orig and a.loss != "pixel":
        raise SystemExit("--recipe original 은 pixel 손실 전용")
    a.epochs = a.epochs or (75 if orig else 50)
    device = torch.device("cuda")

    enc, ef_dir, enc_name = None, None, ""
    if a.loss == "feature":
        if not a.extract_config:
            raise SystemExit("--loss feature 에는 --extract_config 가 필요")
        from diff_encoder import DiffEncoder
        ec = get_config(a.extract_config)
        ef_dir, enc_name = ec.output_dir, Path(a.extract_config).parent.name
        enc = DiffEncoder(ec.encoder, getattr(ec, "model_id", None), getattr(ec, "windows", None)).to(device)

    va = PairDataset(a.pairs_dir, "val", a.views, ef_dir)
    if a.check_encoder:
        check_encoder(enc, va, a.check_encoder, device, a.amp)
        return
    tr = PairDataset(a.pairs_dir, "train", a.views, ef_dir, a.max_train)

    run = f"unet_{a.loss}" + ("orig" if orig else "") + (f"_{enc_name}" if enc_name else "") + f"_nv{a.views}_s{a.seed}"
    if a.init_ckpt:                                           # 초기화·픽셀 항이 다른 실험은 다른 폴더로 (이전 실행의 last.pt를 이어 받지 않게)
        run += "_init"
    if a.loss in ("feature", "window") and a.lambda_pixel > 0:
        run += f"_lp{a.lambda_pixel:g}"
    out = Path(a.out_dir) / run
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s", datefmt="%m/%d/%Y %H:%M:%S",
                        handlers=[logging.StreamHandler(), logging.FileHandler(out / "log.txt", encoding="utf-8")])
    set_seed(a.seed)
    unet = ArtifactUNet(base=a.base).to(device)
    if a.init_ckpt:
        ck0 = torch.load(a.init_ckpt, map_location=device, weights_only=False)
        unet.load_state_dict(ck0["model"] if "model" in ck0 else ck0)
        logger.info(f"  초기 가중치: {a.init_ckpt} (epoch {ck0.get('epoch', '?') if isinstance(ck0, dict) else '?'})")
    ema = EMA(unet, decay=a.ema)
    optim = (torch.optim.Adam(unet.parameters(), lr=a.lr) if orig
             else torch.optim.AdamW(unet.parameters(), lr=a.lr, weight_decay=a.wd))
    logger.info(f"==== {run}  train={len(tr):,}  val={len(va):,}  params={n_params(unet) / 1e6:.1f}M  args={vars(a)}")

    start, best, curves = 1, (float("inf"), 0), {"train": [], "val_pixel": [], "val_emb": []}
    last = out / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        unet.load_state_dict(ck["model"]); ema.shadow = ck["ema"]; optim.load_state_dict(ck["optim"])
        start, best, curves = ck["epoch"] + 1, tuple(ck["best"]), ck["curves"]
        logger.info(f"  이어서 학습: epoch {start}부터 (best val={best[0]:.6f} @ {best[1]})")

    g = torch.Generator().manual_seed(a.seed)
    tl = DataLoader(tr, batch_size=a.bs, shuffle=True, generator=g, num_workers=a.num_workers,
                    pin_memory=True, drop_last=True, persistent_workers=a.num_workers > 0)
    vl = DataLoader(va, batch_size=a.bs * 2, shuffle=False, num_workers=a.num_workers, pin_memory=True)
    key = "val_pixel" if a.loss == "pixel" else "val_emb"
    t0 = time.time()
    for ep in range(start, a.epochs + 1):
        unet.train()
        losses = []
        if orig:                                              # 원 코드 step_decay: lr = 1e-4 / (epoch + 1), epoch은 0부터
            for gp in optim.param_groups:
                gp["lr"] = a.lr / ep
        for x, y, ef in tl:
            x, y, ef = x.to(device, non_blocking=True), y.to(device, non_blocking=True), ef.to(device, non_blocking=True)
            if orig:                                          # 배치마다 0·90·180·270° 중 하나 (원 코드는 영상마다)
                k = int(torch.randint(0, 4, (1,)).item())
                x, y = torch.rot90(x, k, (2, 3)), torch.rot90(y, k, (2, 3))
            optim.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.amp):
                loss, _, _ = loss_terms(unet, enc, x, y, ef, a)
            loss.backward()
            if not orig:
                nn.utils.clip_grad_norm_(unet.parameters(), 1.0)
            optim.step()
            ema.update()
            losses.append(loss.item())
        curves["train"].append(float(np.mean(losses)))

        raw = {k: v.clone() for k, v in unet.state_dict().items()}
        ema.apply_shadow()
        v_pix, v_emb = validate(unet, enc, vl, a, device)
        ema_sd = {k: v.detach().cpu().clone() for k, v in unet.state_dict().items()}
        ema.restore(raw)
        curves["val_pixel"].append(v_pix); curves["val_emb"].append(v_emb)
        cur, flag = curves[key][-1], ""
        if orig:
            cur, ema_sd = validate(unet, enc, vl, a, device)[0], {k: v.detach().cpu().clone() for k, v in raw.items()}
        if (ep == a.epochs) if orig else (cur < best[0]):
            best, flag = (cur, ep), ("final" if orig else "best")
            torch.save({"model": ema_sd, "epoch": ep, "val": cur, "select": "last_epoch_raw" if orig else key, "args": vars(a),
                        "base": a.base, "n_params": n_params(unet)}, out / "best.pt")
        torch.save({"model": unet.state_dict(), "ema": ema.shadow, "optim": optim.state_dict(), "epoch": ep,
                    "best": best, "curves": curves}, str(last) + ".tmp")
        os.replace(str(last) + ".tmp", last)
        json.dump(curves, open(out / "curves.json", "w"))
        psnr = 10 * np.log10(1.0 / max(v_pix, 1e-12))
        logger.info(f"  ep {ep:3d}/{a.epochs}  train={curves['train'][-1]:.6f}  val_pixel(EMA)={v_pix:.6f} (PSNR {psnr:.2f} dB, proxy 전 범위)"
                    + (f"  val_{'win' if a.loss == 'window' else 'emb'}(EMA)={v_emb:.6f}" if v_emb is not None else "")
                    + f"  {flag}  ({time.time() - t0:.0f}s)")
    logger.info(f"==== done {run}  best {key}={best[0]:.6f} @ epoch {best[1]}  ({(time.time() - t0) / 3600:.2f} h, 이번 실행분)")


if __name__ == "__main__":
    main()
