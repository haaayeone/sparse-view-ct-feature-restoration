"""
cost_measure.py — 이미지 도메인 복원(U-Net)과 임베딩 도메인 복원(g)의 계산 비용을 같은 GPU에서 잰다.
(재투고용 새 코드, 2026-12-15. 기존 코드는 수정하지 않고 import만 함)

재는 경로 (모두 256×256 FBP 영상 1장에서 출발, 인코더 포함)
  baseline : FBP → 인코더                      (보정 없음, 모든 경로의 공통 비용)
  unet     : FBP → U-Net → 인코더
  g        : FBP → 인코더 → g
  hybrid   : FBP → U-Net → 인코더 → g
  tv       : FBP → TV(CPU, scikit-image) → 인코더   (TV는 CPU 시간 따로)

항목
  - 파라미터 수 (U-Net, g, 인코더)
  - FLOPs/장 (torch.utils.flop_counter, 행렬곱·합성곱 기준. 2×MAC)
  - 추론 지연: 배치 1의 장당 지연(중앙값)과 배치 64의 장당 처리 시간, CUDA 이벤트, warm-up 후 반복
  - 최대 GPU 메모리 (배치 1, 64)
  - 학습 스텝 시간: 각자의 실제 학습 설정(U-Net 배치 32 bf16, feature 손실 U-Net 배치 16 bf16, g 배치 256 fp16)으로
    한 스텝 시간을 재고, 에폭·전체 학습 시간을 계산 (U-Net 3,000 study 50 에폭, g 전체 200 에폭, g_m 200 에폭)
  - 데이터 준비 비용: g는 학습 전에 sparse·기준 임베딩을 뽑아야 하므로 (인코더 시간 × 학습 slice 수 × 2)도 출력

인코더는 diff_encoder.DiffEncoder(윈도우·리사이즈·정규화를 GPU에서 하는 경로)로 잰다. 실제 추출은 PIL로 CPU에서
전처리하지만, 모든 경로에 같은 인코더 비용이 들어가므로 비교에는 영향이 없다.

※ 다른 학습이 GPU를 쓰는 중이면 지연 시간이 부풀려진다. 시작할 때 GPU 사용 중인 프로세스가 있으면 경고한다.

실행 위치: 서버, 저장소 루트. 10~20분.
Usage:
  python img_restore/fair_compare/cost_measure.py --views 6
  # 결과: img_restore/fair_compare/cost/cost_nv6.json, 화면에 표
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "img_restore"))
os.chdir(ROOT)
from utils import get_config                 # noqa: E402
from train_baselines import ResidualMLP      # noqa: E402
from unet import ArtifactUNet                # noqa: E402
from diff_encoder import DiffEncoder         # noqa: E402
from make_pairs import SCALE                 # noqa: E402


def gpu_busy():
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
                             capture_output=True, text=True).stdout.strip()
        others = [l for l in out.splitlines() if l and str(os.getpid()) not in l]
        return others
    except Exception:
        return []


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def flops(fn, x):
    from torch.utils.flop_counter import FlopCounterMode
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        fn(x)
    return fc.get_total_flops() / x.shape[0]


def timed(fn, x, warm=10, rep=50, amp=None):
    """반환: (장당 ms 중앙값, 최대 메모리 MB)"""
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    ctx = (lambda: torch.autocast("cuda", dtype=amp)) if amp else (lambda: torch.autocast("cuda", enabled=False))
    with torch.no_grad(), ctx():
        for _ in range(warm):
            fn(x)
        torch.cuda.synchronize()
        ts = []
        for _ in range(rep):
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record(); fn(x); e.record(); torch.cuda.synchronize()
            ts.append(s.elapsed_time(e))
    return float(np.median(ts)) / x.shape[0], torch.cuda.max_memory_allocated() / 2**20


def train_step_time(step, warm=5, rep=20):
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    for _ in range(warm):
        step()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(rep):
        step()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / rep, torch.cuda.max_memory_allocated() / 2**20


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--views", type=int, default=6)
    ap.add_argument("--extract_config", default="configs/medsiglip_after/extract_medsiglip_after_ref360.yaml")
    ap.add_argument("--tag", default="medsiglip_after_r360")
    ap.add_argument("--unet_ckpt", default=None, help="기본 img_restore/runs/unet_pixel_nv{V}_s42/best.pt")
    ap.add_argument("--g_weights", default=None, help="기본 compare/weights/{tag}_nv{V}__mlp__s42.pt")
    ap.add_argument("--pairs_dir", default="/data0/hayeon/img_pairs")
    ap.add_argument("--tv_weights", default="img_restore/tv/tv_weights.json")
    ap.add_argument("--amp", choices=["fp32", "bf16"], default="fp32", help="추론 정밀도 (모든 경로 동일)")
    ap.add_argument("--rep", type=int, default=50)
    ap.add_argument("--out_dir", default="img_restore/fair_compare/cost")
    a = ap.parse_args()
    v, dev = a.views, torch.device("cuda")
    busy = gpu_busy()
    if busy:
        print("!! 다른 프로세스가 GPU를 쓰는 중 — 지연 시간이 부풀려질 수 있음:\n   " + "\n   ".join(busy))
    gpu = torch.cuda.get_device_name(0)
    amp = torch.bfloat16 if a.amp == "bf16" else None

    ec = get_config(a.extract_config)
    enc = DiffEncoder(ec.encoder, getattr(ec, "model_id", None), getattr(ec, "windows", None)).to(dev).eval()
    unet = ArtifactUNet().to(dev).eval()
    ck = torch.load(a.unet_ckpt or f"img_restore/runs/unet_pixel_nv{v}_s42/best.pt", map_location=dev, weights_only=False)
    unet.load_state_dict(ck["model"])
    D = enc(torch.zeros(1, 1, 256, 256, device=dev)).shape[1]
    g = ResidualMLP(D, 1024, 4).to(dev).eval()
    sd = torch.load(a.g_weights or f"compare/weights/{a.tag}_nv{v}__mlp__s42.pt", map_location="cpu")
    g.load_state_dict({k: t.float() for k, t in sd.items()})

    x_all = np.load(Path(a.pairs_dir) / f"val_nv{v}.u16.npy", mmap_mode="r")
    x64 = torch.from_numpy(np.stack([x_all[i] for i in range(64)]).astype(np.float32) / SCALE)[:, None].to(dev)
    x1 = x64[:1]

    routes = {
        "baseline": lambda x: enc(x),
        "unet": lambda x: enc(unet(x).clamp_min(0)),
        "g": lambda x: g(enc(x)),
        "hybrid": lambda x: g(enc(unet(x).clamp_min(0))),
    }
    res = {"gpu": gpu, "views": v, "precision": a.amp, "gpu_shared_with": busy,
           "params_M": {"unet": n_params(unet) / 1e6, "g": n_params(g) / 1e6, "encoder": n_params(enc) / 1e6},
           "routes": {}}
    comp = {"encoder": lambda x: enc(x), "unet": lambda x: unet(x), "g": lambda x: g(x)}
    res["gflops_per_slice"] = {"encoder": flops(comp["encoder"], x1) / 1e9, "unet": flops(comp["unet"], x1) / 1e9,
                               "g": flops(comp["g"], torch.zeros(1, D, device=dev)) / 1e9}
    for name, fn in routes.items():
        l1, m1 = timed(fn, x1, rep=a.rep, amp=amp)
        l64, m64 = timed(fn, x64, rep=max(10, a.rep // 5), amp=amp)
        res["routes"][name] = {"latency_ms_bs1": l1, "ms_per_slice_bs64": l64, "peak_mem_MB_bs1": m1, "peak_mem_MB_bs64": m64}
        print(f"  {name:<9} bs1 {l1:8.2f} ms/장   bs64 {l64:7.2f} ms/장   mem {m1:7.0f} / {m64:7.0f} MB")

    # TV (CPU, 실제 슬라이스 20장, 고른 가중치)
    try:
        from skimage.restoration import denoise_tv_chambolle
        w = json.load(open(a.tv_weights))[str(v)]["weight"]
        xs = [x_all[i].astype(np.float32) / SCALE for i in range(20)]
        t0 = time.perf_counter()
        for xi in xs:
            denoise_tv_chambolle(xi, weight=w)
        res["tv_cpu_ms_per_slice"] = (time.perf_counter() - t0) / len(xs) * 1000
        res["tv_weight"] = w
        print(f"  tv (CPU) {res['tv_cpu_ms_per_slice']:.1f} ms/장 (weight {w:g}) + baseline 인코더 시간")
    except Exception as e:
        print("  tv 측정 건너뜀:", e)

    # 학습 스텝 시간 (각자의 실제 학습 설정)
    unet_t = ArtifactUNet().to(dev); unet_t.load_state_dict(ck["model"]); unet_t.train()
    opt_u = torch.optim.AdamW(unet_t.parameters(), lr=1e-4, weight_decay=1e-4)
    xb = x64[:32]; yb = xb.clone()

    def step_unet_pixel():
        opt_u.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = F.mse_loss(unet_t(xb).float(), yb)
        loss.backward(); torch.nn.utils.clip_grad_norm_(unet_t.parameters(), 1.0); opt_u.step()

    xf = x64[:16]; ef = torch.zeros(16, D, device=dev)

    def step_unet_feature():
        opt_u.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = unet_t(xf)
            loss = F.mse_loss(enc(out), ef) + F.mse_loss(out.float(), xf)
        loss.backward(); torch.nn.utils.clip_grad_norm_(unet_t.parameters(), 1.0); opt_u.step()

    g_t = ResidualMLP(D, 1024, 4).to(dev).train()
    opt_g = torch.optim.AdamW(g_t.parameters(), lr=1e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda")
    eu = torch.randn(256, D, device=dev).half(); efg = torch.randn(256, D, device=dev).half()

    def step_g():
        opt_g.zero_grad()
        with torch.autocast("cuda"):
            loss = F.mse_loss(g_t(eu.float()), efg.float())
        scaler.scale(loss).backward(); scaler.unscale_(opt_g)
        torch.nn.utils.clip_grad_norm_(g_t.parameters(), 1.0); scaler.step(opt_g); scaler.update()

    n_sub, n_full = 103808, 526481
    spec = {"unet_pixel": (step_unet_pixel, 32, n_sub, 50), "unet_feature": (step_unet_feature, 16, n_sub, 10),
            "g_full": (step_g, 256, n_full, 200), "g_matched": (step_g, 256, n_sub, 200)}
    res["training"] = {}
    for name, (fn, bs, n, ep) in spec.items():
        t, m = train_step_time(fn)
        it = n // bs
        res["training"][name] = {"s_per_step": t, "batch": bs, "steps_per_epoch": it, "epochs": ep,
                                 "h_per_epoch": t * it / 3600, "h_total": t * it * ep / 3600, "peak_mem_MB": m}
        print(f"  train {name:<13} {t * 1000:8.1f} ms/step  ×{it:,} = {t * it / 60:6.1f} min/epoch  ×{ep} = {t * it * ep / 3600:6.2f} h"
              f"   mem {m:6.0f} MB")
    enc_ms = res["routes"]["baseline"]["ms_per_slice_bs64"]
    res["embedding_extraction_h"] = {"g_full_pairs": enc_ms * n_full * 2 / 3.6e6, "g_matched_pairs": enc_ms * n_sub * 2 / 3.6e6}
    print(f"  g 학습 전 임베딩 추출(sparse+기준): 전체 {res['embedding_extraction_h']['g_full_pairs']:.2f} h, "
          f"3,000 study {res['embedding_extraction_h']['g_matched_pairs']:.2f} h")
    print(f"  파라미터(M) {json.dumps({k: round(x, 1) for k, x in res['params_M'].items()})}   "
          f"GFLOPs/장 {json.dumps({k: round(x, 3) for k, x in res['gflops_per_slice'].items()})}")

    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    f = out / f"cost_nv{v}.json"
    json.dump(res, open(f, "w"), indent=1)
    print(f"GPU: {gpu}  →  {f}")


if __name__ == "__main__":
    main()
