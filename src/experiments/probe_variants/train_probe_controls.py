"""
experiments/probe_variants/train_probe_controls.py — 대조군 probe: "복원 없이, 희소 투영 임베딩에 라벨로 직접 학습하면?"

2026-12-20 작성. CMPB 투고 전 검토의견의 P0 항목(Major 2)에 답하는 실험이다.
기존 코드, 원고 probe(weights/linprobe_*.best.pt), 복원기(compare/weights/*), train_probe_variants.py 의
결과(compare_probe/)는 읽기만 하고 건드리지 않는다. 새 결과는 모두 compare_probe_controls/ 에 쓴다.

질문
  원고의 방법은 "E_f로 학습한 선형 probe(P_f)는 그대로 두고, 복원기 g로 E_u를 E_r로 고친다"이다.
  검토의견: 복원 경로는 1,520만 파라미터 MLP(g)를 쓰는데 비교 상대(probe 재학습)는 조정하지 않은 선형 분류기뿐이다.
  같은 크기의 MLP를 E_u에 라벨로 직접 학습시키거나, 선형 probe를 제대로 조정하면 차이가 사라질 수 있다.

조건 (view마다, 모두 같은 test 검사 3,262건으로 평가)
  Pf_on_r_mlp     P_f(E_r)            원고의 방법 (기준). g는 라벨 없이 학습, P_f는 E_f 라벨로 학습
  Pu_on_u         P_u(E_u)            원고 Table 5의 probe 재학습 (원고와 같은 레시피; compare_probe/ 에 있으면 그대로 씀)
  PuStd_on_u      조정한 선형 probe    E_u를 표준화하고 L2 정규화 로지스틱 회귀를 L-BFGS로 수렴까지, λ는 val AUROC로 선택
  Pfu_on_u, _on_f 합쳐 학습한 선형     E_f와 E_u를 합친 데이터로 위와 같이 학습 (probe 하나로 두 조건에 대응하는지)
  MLPu_on_u       MLP probe           g와 같은 몸통(SwiGLU 블록 × depth, 폭 hidden) + 선형 출력. E_u → 6개 라벨, BCE.
                                      AdamW 1e-4, 배치 256 (g와 같음), weight decay는 val AUROC로 선택, 매 에폭 val로 조기 종료
  PfStd_on_f/u/r  조정한 P_f           E_f로 PuStd와 같은 방법으로 학습. "조정한 probe끼리" 비교하기 위한 것:
                                      PfStd(E_r) 대 PuStd(E_u), PfStd(E_r) 대 MLPu(E_u)
  선택(λ, weight decay, 에폭)은 전부 val에서만 한다. test는 평가에만 쓴다.

읽는 법 (결과 보기 전에 적어 둠)
  MLPu_on_u < Pf_on_r_mlp   같은 크기의 모델을 라벨로 직접 학습해도 복원보다 낮다 → 원고의 주장 유지
  MLPu_on_u ≥ Pf_on_r_mlp   성능 우위는 없다. 남는 차별점은 "복원기는 출혈 라벨 없이 학습하고 기존 probe를 그대로 쓴다"는 점
  PuStd_on_u ≫ Pu_on_u      원고 Table 5의 차이(0.008–0.022)는 probe를 조정하지 않아서 생긴 부분이 있다

출력
  compare_probe_controls/results/{tag}__{조건}__s{seed}.json, preds/..._test.npz, weights/, logs/
  results_probe_controls_matrix.csv      인코더 × view 행, 조건 열: 평균 AUROC (6개 라벨)
  results_probe_controls_bootstrap.csv   (--B > 0) AUROC 95% CI, Δ = AUROC(기준) − AUROC(조건), 검사 단위 paired bootstrap, Holm

실행 위치: 서버 (GPU). 조건(인코더 × view) 하나에 대략 30–45분 예상 (데이터 로딩 약 10분 포함; 실제 시간은 로그로 확인).
Usage (서버):
  conda activate hayeon
  cd src
  python experiments/probe_variants/train_probe_controls.py --smoke                                  # 1분 동작 확인 (가짜 데이터, 파일 불필요)
  python experiments/probe_variants/train_probe_controls.py --views 6 --B 2000                       # MedSigLIP 6 view 먼저
  python experiments/probe_variants/train_probe_controls.py --views 6 23 45 90 --B 2000              # MedSigLIP (Table 5, 7의 view)
  python experiments/probe_variants/train_probe_controls.py --encoders medsiglip_after siglip dinov2 resnet50 densenet121 \
         --views 6 12 23 45 90 180 --B 2000                                         # 전 인코더, 전 view
  끊기면 같은 명령으로 이어서 실행된다 (결과가 있는 조건은 건너뜀).
"""
import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]                                    # 코드 루트 (저장소의 src/)
for p in (HERE, ROOT / "analysis", ROOT):
    sys.path.insert(0, str(p))
os.chdir(ROOT)

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from data import CTFeatureMapDataset
from probe import LinearProbe
from diffusion.model import SwiGLUBlock
from train_diffusion import load_to_ram, get_probs, set_seed
from utils import get_config
from compare_restorers import auroc_per_label, build_model, restore, LABELS_DEFAULT
from collect_restorers import bootstrap_tag, write_csv
from bootstrap_study import ci, p_two_sided, holm
from train_probe_variants import train_probe as train_probe_plain, train_cfg

logger = logging.getLogger("probe_controls")
logger.setLevel(logging.INFO)
logger.propagate = False
if not logger.handlers:
    _sh = logging.StreamHandler()
    _sh.setFormatter(logging.Formatter("%(asctime)s - %(message)s", "%m/%d/%Y %H:%M:%S"))
    logger.addHandler(_sh)

CONTROLS = ["plain", "lin_std", "union", "mlp", "ref_std"]
METHODS_OF = {"plain": ["Pu_on_u"], "lin_std": ["PuStd_on_u"], "union": ["Pfu_on_u", "Pfu_on_f"],
              "mlp": ["MLPu_on_u"], "ref_std": ["PfStd_on_f", "PfStd_on_u", "PfStd_on_r_mlp"]}
REF = "Pf_on_r_mlp"                                       # 원고의 방법
COLS = ["Pf_on_r_mlp", "Pu_on_u", "PuStd_on_u", "Pfu_on_u", "Pfu_on_f", "MLPu_on_u",
        "PfStd_on_f", "PfStd_on_u", "PfStd_on_r_mlp"]
# 검정할 비교: 기준 − 조건
COMPARE = {"Pf_on_r_mlp": ["Pu_on_u", "PuStd_on_u", "Pfu_on_u", "MLPu_on_u", "PfStd_on_r_mlp"],
           "PfStd_on_r_mlp": ["PuStd_on_u", "Pfu_on_u", "MLPu_on_u"]}


# ── 모델 ────────────────────────────────────────────────────────────────────────

class StdLinearProbe(nn.Module):
    """표준화 + 선형 분류기. forward는 LinearProbe와 같은 형식(라벨별 logit 리스트)이라 get_probs를 그대로 쓴다."""

    def __init__(self, in_dim, num_labels, mu=None, sd=None):
        super().__init__()
        self.register_buffer("mu", torch.zeros(1, in_dim) if mu is None else mu.detach().clone().float())
        self.register_buffer("sd", torch.ones(1, in_dim) if sd is None else sd.detach().clone().float())
        self.fc = nn.Linear(in_dim, num_labels)

    def logits(self, x):
        return self.fc((x.float() - self.mu) / self.sd)

    def forward(self, x):
        lg = self.logits(x)
        return [lg[:, i:i + 1] for i in range(lg.size(1))]


class MLPProbe(nn.Module):
    """복원기 g(ResidualMLP)와 같은 몸통(SwiGLU 블록 × depth, 폭 hidden)에 선형 출력(hidden → 라벨 수)을 붙인 분류기.
    g와 다른 점은 마지막 층뿐이다 (g: hidden → 임베딩 차원, 이 probe: hidden → 라벨 수)."""

    def __init__(self, in_dim, num_labels, hidden=1024, depth=4, mu=None, sd=None):
        super().__init__()
        self.register_buffer("mu", torch.zeros(1, in_dim) if mu is None else mu.detach().clone().float())
        self.register_buffer("sd", torch.ones(1, in_dim) if sd is None else sd.detach().clone().float())
        layers = [SwiGLUBlock(in_dim, hidden, hidden)]
        for _ in range(depth - 1):
            layers.append(SwiGLUBlock(hidden, hidden, hidden))
        self.blocks = nn.Sequential(*layers)
        self.head = nn.Linear(hidden, num_labels)

    def logits(self, x):
        return self.head(self.blocks((x.float() - self.mu) / self.sd))

    def forward(self, x):
        lg = self.logits(x)
        return [lg[:, i:i + 1] for i in range(lg.size(1))]


def n_params(m):
    return int(sum(p.numel() for p in m.parameters()))


def mean_auroc(prob, y, label_cols):
    per = auroc_per_label(prob, y, label_cols)
    return float(np.nanmean(list(per.values()))), per


def moments(X):
    """열별 평균과 표준편차 (1, D). 표준편차가 0인 열은 1로 둔다."""
    mu = X.mean(0, keepdim=True)
    sd = X.std(0, keepdim=True)
    return mu, torch.where(sd > 1e-8, sd, torch.ones_like(sd))


def to_device(X, device):
    """GPU 메모리가 모자라면 CPU에 둔다 (느려지지만 결과는 같다)."""
    try:
        return X.to(device)
    except RuntimeError as e:                              # CUDA out of memory
        if "out of memory" not in str(e).lower():
            raise
        logger.info("    (GPU 메모리 부족: 학습 데이터를 CPU에 두고 배치만 GPU로 보냄)")
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return X


# ── 학습 ────────────────────────────────────────────────────────────────────────

def fit_logreg(X_tr, Y_tr, X_va, y_va, label_cols, lambdas, device, max_iter):
    """표준화 + L2 정규화 로지스틱 회귀 (라벨별 독립, 전체 배치 L-BFGS). 손실 = 평균 BCE + λ·‖W‖².
    λ는 큰 값부터 차례로 풀고(앞의 해에서 이어서), val 평균 AUROC가 가장 높은 것을 고른다.
    GPU 메모리가 모자라면 CPU에서 푼다 (느려지지만 결과는 같다). 반환: (probe, 기록 dict)"""
    try:
        return _fit_logreg(X_tr, Y_tr, X_va, y_va, label_cols, lambdas, device, max_iter, device)
    except RuntimeError as e:
        if "out of memory" not in str(e).lower() or device.type != "cuda":
            raise
        logger.info("    (GPU 메모리 부족: 이 probe는 CPU에서 풉니다)")
        torch.cuda.empty_cache()
        return _fit_logreg(X_tr, Y_tr, X_va, y_va, label_cols, lambdas, torch.device("cpu"), max_iter, device)


def _fit_logreg(X_tr, Y_tr, X_va, y_va, label_cols, lambdas, dev, max_iter, out_device):
    D, L = X_tr.size(1), Y_tr.size(1)
    mu, sd = moments(X_tr)
    Xg = X_tr.to(dev, dtype=torch.float32, copy=True)      # 항상 복사본 (원본 X_tr은 그대로 둠)
    Xg.sub_(mu.to(dev)).div_(sd.to(dev))                   # 제자리 표준화: 메모리 피크를 한 벌로 유지
    Yg = Y_tr.to(dev).float()
    device = dev
    fc = nn.Linear(D, L).to(device)
    nn.init.zeros_(fc.weight)
    nn.init.zeros_(fc.bias)
    best, trace = None, []
    for lam in sorted(lambdas, reverse=True):
        t0 = time.time()
        optim = torch.optim.LBFGS(fc.parameters(), lr=1.0, max_iter=max_iter, history_size=20,
                                  line_search_fn="strong_wolfe", tolerance_grad=1e-7, tolerance_change=1e-10)
        calls = [0]

        def closure():
            optim.zero_grad()
            loss = F.binary_cross_entropy_with_logits(fc(Xg), Yg) + lam * fc.weight.pow(2).sum()
            loss.backward()
            calls[0] += 1
            return loss

        optim.step(closure)
        with torch.no_grad():
            bce = F.binary_cross_entropy_with_logits(fc(Xg), Yg).item()
        probe = StdLinearProbe(D, L, mu, sd).to(device)
        probe.fc.load_state_dict(fc.state_dict())
        probe.eval()
        auc, _ = mean_auroc(get_probs(probe, X_va, device), y_va, label_cols)
        trace.append(dict(lam=lam, train_bce=round(bce, 6), val_auroc=round(auc, 5), closure_calls=calls[0]))
        logger.info(f"    λ={lam:<8g} train BCE={bce:.5f}  val_AUROC={auc:.4f}  ({calls[0]} evals, {time.time() - t0:.0f}s)")
        if best is None or auc > best[0]:
            best = (auc, lam, {k: v.detach().cpu().clone() for k, v in probe.state_dict().items()})
    del Xg, Yg
    probe = StdLinearProbe(D, L, mu, sd).to(out_device)
    probe.load_state_dict(best[2])
    probe.eval()
    return probe, dict(selected_lambda=best[1], best_val_auroc=best[0], grid=trace, n_params=n_params(probe))


def fit_mlp(X_tr, Y_tr, X_va, y_va, label_cols, hp, wds, device, seed):
    """MLP probe. weight decay마다 한 번씩 학습하고 val 평균 AUROC가 가장 높은 것을 고른다.
    매 에폭 val AUROC를 재고, patience 에폭 동안 나아지지 않으면 멈춘다 (가장 좋았던 에폭의 가중치 사용)."""
    D, L, N = X_tr.size(1), Y_tr.size(1), X_tr.size(0)
    mu, sd = moments(X_tr)
    Xg, Yg = to_device(X_tr, device), to_device(Y_tr, device)
    best_all, trace = None, []
    for wd in wds:
        set_seed(seed)
        model = MLPProbe(D, L, hp["hidden"], hp["depth"], mu, sd).to(device)
        optim = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=wd)
        best, wait, t0 = None, 0, time.time()
        for ep in range(1, hp["epochs"] + 1):
            model.train()
            perm, losses = torch.randperm(N, device=Xg.device), []
            for i in range(0, N, hp["bs"]):
                idx = perm[i:i + hp["bs"]]
                loss = F.binary_cross_entropy_with_logits(model.logits(Xg[idx].to(device)), Yg[idx].to(device).float())
                optim.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optim.step()
                losses.append(loss.item())
            model.eval()
            auc, _ = mean_auroc(get_probs(model, X_va, device), y_va, label_cols)
            flag = ""
            if best is None or auc > best[0]:
                best, wait, flag = (auc, ep, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}), 0, " *"
            else:
                wait += 1
            logger.info(f"    wd={wd:g} ep {ep:2d}  loss={np.mean(losses):.5f}  val_AUROC={auc:.4f}{flag}  ({time.time() - t0:.0f}s)")
            if wait >= hp["patience"] and ep >= hp["min_epochs"]:
                logger.info(f"    early stop at ep {ep} (best ep {best[1]})")
                break
        trace.append(dict(weight_decay=wd, best_val_auroc=round(best[0], 5), best_epoch=best[1], epochs_run=ep,
                          seconds=round(time.time() - t0)))
        if best_all is None or best[0] > best_all[0]:
            best_all = (best[0], wd, best[1], best[2])
        del model, optim
    del Xg, Yg
    model = MLPProbe(D, L, hp["hidden"], hp["depth"], mu, sd).to(device)
    model.load_state_dict(best_all[3])
    model.eval()
    return model, dict(selected_weight_decay=best_all[1], best_val_auroc=best_all[0], best_epoch=best_all[2],
                       grid=trace, n_params=n_params(model), hidden=hp["hidden"], depth=hp["depth"])


# ── 데이터 ──────────────────────────────────────────────────────────────────────

def load_real(opt, label_cols, pooling, a):
    df = pd.read_csv(opt.csv_path)
    X, Y, ids = {}, {}, None
    for s in ("train", "val", "test"):
        ds = CTFeatureMapDataset(df, opt.full_feature_dir, opt.under_feature_dir, label_cols, s, pooling)
        logger.info(f"Loading {s} ({len(ds)} slices)...")
        X[("f", s)], X[("u", s)], Y[s] = load_to_ram(ds, num_workers=a.num_workers)
        if s == "test":
            ids = (np.asarray(ds.df["slice_id"].astype(str), dtype=str),
                   np.asarray(ds.df[a.study_col].astype(str), dtype=str))
    return X, Y, ids


def load_smoke(seed, label_cols, D=64):
    """동작 확인용 가짜 데이터. 숫자에는 아무 의미가 없다."""
    g0 = torch.Generator().manual_seed(1000)                # E_f와 라벨: view와 무관 (실제 데이터와 같은 구조)
    gv = torch.Generator().manual_seed(2000 + seed)         # E_u: view마다 다름
    L = len(label_cols)
    W = torch.randn(L, D, generator=g0)
    A = 0.5 * torch.eye(D) + 0.3 * torch.randn(D, D, generator=gv)
    prev = torch.tensor([0.03, 0.10, 0.08, 0.10, 0.12, 0.0])[:L]
    X, Y, ids = {}, {}, None
    for s, n in (("train", 6000), ("val", 1500), ("test", 2400)):
        y = (torch.rand(n, L, generator=g0) < prev).float()
        y[:, -1] = y[:, :-1].max(1).values                # any
        ef = torch.randn(n, D, generator=g0) + 0.8 * y @ W
        eu = torch.tanh(ef @ A) + 0.5 * torch.randn(n, D, generator=gv)
        X[("f", s)], X[("u", s)], Y[s] = ef, eu, y
        if s == "test":
            ids = (np.array([f"sl{i}" for i in range(n)]), np.array([f"st{i // 30}" for i in range(n)]))
    return X, Y, ids


def smoke_models(X, Y, emb_dim, L, hp_g, device):
    """가짜 P_f와 g (smoke 전용): 몇 스텝만 학습."""
    set_seed(0)
    pf = LinearProbe(emb_dim, L).to(device)
    g = build_model("mlp", emb_dim, hp_g).to(device)
    o1 = torch.optim.Adam(pf.parameters(), lr=1e-2)
    o2 = torch.optim.Adam(g.parameters(), lr=1e-3)
    ef, eu, y = X[("f", "train")].to(device), X[("u", "train")].to(device), Y["train"].to(device)
    for _ in range(150):
        idx = torch.randint(0, ef.size(0), (256,), device=device)
        l1 = F.binary_cross_entropy_with_logits(torch.cat(pf(ef[idx]), 1), y[idx])
        o1.zero_grad(); l1.backward(); o1.step()
        l2 = F.mse_loss(g(eu[idx]), ef[idx])
        o2.zero_grad(); l2.backward(); o2.step()
    return pf.eval(), g.eval()


# ── 실행 ────────────────────────────────────────────────────────────────────────

def base_of(tag):
    return tag.rsplit("_nv", 1)[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--encoders", nargs="+", default=["medsiglip_after"],
                    help="medsiglip_after siglip dinov2 resnet50 densenet121")
    ap.add_argument("--views", nargs="+", type=int, default=[6])
    ap.add_argument("--controls", nargs="+", default=CONTROLS, choices=CONTROLS)
    ap.add_argument("--seed", type=int, default=42, help="복원기 가중치 seed이자 probe 학습 seed")
    ap.add_argument("--weights_dir", default="compare/weights", help="복원기 g 가중치 ({tag}__mlp__s{seed}.pt)")
    ap.add_argument("--reuse_dir", default="compare_probe", help="이미 학습한 P_u가 있으면 그대로 씀 (원고 Table 5와 같은 probe)")
    ap.add_argument("--out_dir", default="compare_probe_controls")
    ap.add_argument("--csv_dir", default=".")
    ap.add_argument("--lambdas", nargs="+", type=float, default=[1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 0.0],
                    help="선형 probe의 L2 정규화 세기 후보")
    ap.add_argument("--lbfgs_iter", type=int, default=500)
    ap.add_argument("--mlp_wds", nargs="+", type=float, default=[1e-4, 1e-2], help="MLP probe의 weight decay 후보")
    ap.add_argument("--mlp_epochs", type=int, default=40)
    ap.add_argument("--mlp_patience", type=int, default=6)
    ap.add_argument("--B", type=int, default=0, help="bootstrap 반복 수 (0이면 생략, 원고와 같게 2000)")
    ap.add_argument("--study_col", default="study_id")
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--smoke", action="store_true", help="가짜 데이터로 전체 흐름만 확인 (파일·GPU 불필요, 약 1분)")
    a = ap.parse_args()

    if a.smoke:
        a.out_dir, a.csv_dir = "compare_probe_controls_smoke", "compare_probe_controls_smoke"
        a.encoders, a.views = ["smoke"], [6, 23]
        a.lbfgs_iter, a.mlp_epochs, a.mlp_patience, a.B = 60, 3, 2, 20
    out = Path(a.out_dir)
    for sub in ("results", "preds", "weights", "logs"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(out / "logs" / f"controls_{datetime.now():%Y%m%d_%H%M%S}.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s - %(message)s", "%m/%d/%Y %H:%M:%S"))
    logger.addHandler(fh)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    want = [REF] + [m for c in CONTROLS if c in a.controls for m in METHODS_OF[c]]
    logger.info(f"==== probe controls  encoders={a.encoders}  views={a.views}  controls={a.controls}  seed={a.seed}  "
                f"device={device}  smoke={a.smoke}")

    for enc in a.encoders:
        for v in a.views:
            t_cond = time.time()
            if a.smoke:
                opt = argparse.Namespace(tag=f"smoke_r360_nv{v}", pooling="none", lr=1e-3, weight_decay=1e-4,
                                         num_epochs=20, patience=20, diffusion_batch=256, diffusion_hidden=128,
                                         diffusion_depth=2, diffusion_lr=1e-3)
                cfg = "(smoke)"
            else:
                cfg = train_cfg(enc, v)
                if not os.path.exists(cfg):
                    logger.info(f"!! config 없음, 건너뜀: {cfg}")
                    continue
                opt = get_config(cfg)
            tag, pooling = opt.tag, getattr(opt, "pooling", "none")
            label_cols = getattr(opt, "label_cols", LABELS_DEFAULT)
            L = len(label_cols)
            todo = [m for m in want if not (out / "results" / f"{tag}__{m}__s{a.seed}.json").exists()]
            if not todo:
                logger.info(f"---- skip {tag} (결과 있음)")
                continue
            pf_ckpt = f"weights/linprobe_{tag}_{pooling}.best.pt"
            g_ckpt = f"{a.weights_dir}/{tag}__mlp__s{a.seed}.pt"
            if not a.smoke:
                missing = [p for p in (pf_ckpt, g_ckpt) if not os.path.exists(p)]
                if missing:
                    logger.info("!! 파일 없음, 건너뜀: " + ", ".join(missing))
                    continue
            logger.info(f"\n---- {tag}  ({cfg})  할 것: {todo}")
            X, Y, ids = load_smoke(v, label_cols) if a.smoke else load_real(opt, label_cols, pooling, a)
            emb_dim = X[("f", "train")].size(1)
            y_va = Y["val"].numpy().astype(np.uint8)
            y_te = Y["test"].numpy().astype(np.uint8)
            hp_g = dict(T=int(getattr(opt, "diffusion_T", 100)), hidden=int(getattr(opt, "diffusion_hidden", 1024)),
                        depth=int(getattr(opt, "diffusion_depth", 4)))
            hp_mlp = dict(hidden=hp_g["hidden"], depth=hp_g["depth"], lr=float(getattr(opt, "diffusion_lr", 1e-4)),
                          bs=int(getattr(opt, "diffusion_batch", 256)), epochs=a.mlp_epochs,
                          patience=a.mlp_patience, min_epochs=min(5, a.mlp_epochs))

            # 원고의 probe P_f와 복원기 g (읽기만 함)
            if a.smoke:
                pf, g = smoke_models(X, Y, emb_dim, L, hp_g, device)
            else:
                pf = LinearProbe(emb_dim, L).to(device)
                pf.load_state_dict(torch.load(pf_ckpt, map_location=device, weights_only=True))
                pf.eval()
                g = build_model("mlp", emb_dim, hp_g).to(device)
                g.load_state_dict(torch.load(g_ckpt, map_location="cpu", weights_only=True))
            n_g = n_params(g)
            X[("r", "test")] = restore(g, "mlp", X[("u", "test")], hp_g["T"], device)
            del g

            ref = out / "preds" / f"{tag}__ref_test.npz"
            if not ref.exists():
                np.savez_compressed(ref, slice_id=ids[0], study_id=ids[1], label_cols=np.array(label_cols), y=y_te,
                                    p_full=get_probs(pf, X[("f", "test")], device).astype(np.float32),
                                    p_under=get_probs(pf, X[("u", "test")], device).astype(np.float32))

            def save(method, model, rep, info):
                prob = get_probs(model, X[(rep, "test")], device).astype(np.float32)
                auc, per = mean_auroc(prob, y_te, label_cols)
                key = f"{tag}__{method}__s{a.seed}"
                np.savez_compressed(out / "preds" / f"{key}_test.npz", p_rest=prob)
                rec = dict(tag=tag, encoder=enc, base=base_of(tag), view=v, method=method, seed=a.seed, auroc=auc,
                           per_label=per, tested_on=rep, restorer_params=n_g, config=cfg,
                           created=datetime.now().isoformat(), **info)
                with open(out / "results" / f"{key}.json", "w", encoding="utf-8") as f:
                    json.dump(rec, f, indent=1)
                logger.info(f"  → {method:<16} test AUROC={auc:.4f}")

            if REF in todo:
                save(REF, pf, "r", dict(note="manuscript pipeline: frozen P_f on restored embedding", n_params=n_params(pf)))

            if "Pu_on_u" in todo:                                             # 원고 레시피의 probe 재학습
                ck_old = Path(a.reuse_dir) / "weights" / f"linprobe_{tag}__Pu__s{a.seed}.pt"
                ck_new = out / "weights" / f"linprobe_{tag}__Pu__s{a.seed}.pt"
                pu = LinearProbe(emb_dim, L).to(device)
                if ck_old.exists() or ck_new.exists():
                    ck = ck_old if ck_old.exists() else ck_new
                    pu.load_state_dict(torch.load(ck, map_location=device, weights_only=True))
                    pu.eval()
                    info = dict(probe_ckpt=str(ck), reused=True)
                    logger.info(f"  P_u: 이미 학습한 probe 사용 ({ck})")
                else:
                    logger.info("  P_u 학습 (원고 레시피: AdamW 1e-4, 배치 256, 최대 200 에폭)")
                    t0 = time.time()
                    pu, bv, be = train_probe_plain(X[("u", "train")], Y["train"], X[("u", "val")], Y["val"], opt,
                                                   device, a.seed, ck_new)
                    info = dict(probe_ckpt=str(ck_new), reused=False, best_val_auroc=bv, best_epoch=be,
                                seconds=round(time.time() - t0))
                save("Pu_on_u", pu, "u", dict(n_params=n_params(pu), **info))
                del pu

            if "PuStd_on_u" in todo:
                logger.info("  PuStd 학습 (E_u, 표준화 + L2 로지스틱 회귀, L-BFGS)")
                t0 = time.time()
                m, info = fit_logreg(X[("u", "train")], Y["train"], X[("u", "val")], y_va, label_cols, a.lambdas,
                                     device, a.lbfgs_iter)
                save("PuStd_on_u", m, "u", dict(seconds=round(time.time() - t0), **info))
                del m

            if any(k in todo for k in ("Pfu_on_u", "Pfu_on_f")):
                logger.info("  Pfu 학습 (E_f와 E_u를 합쳐서, 선택은 val E_u AUROC)")
                t0 = time.time()
                Xc = torch.cat([X[("f", "train")], X[("u", "train")]])
                Yc = torch.cat([Y["train"], Y["train"]])
                m, info = fit_logreg(Xc, Yc, X[("u", "val")], y_va, label_cols, a.lambdas, device, a.lbfgs_iter)
                del Xc, Yc
                info["seconds"] = round(time.time() - t0)
                save("Pfu_on_u", m, "u", info)
                save("Pfu_on_f", m, "f", info)
                del m

            if "MLPu_on_u" in todo:
                logger.info(f"  MLP probe 학습 (E_u → 라벨; 몸통은 g와 같음: 폭 {hp_mlp['hidden']}, 블록 {hp_mlp['depth']}개)")
                t0 = time.time()
                m, info = fit_mlp(X[("u", "train")], Y["train"], X[("u", "val")], y_va, label_cols, hp_mlp,
                                  a.mlp_wds, device, a.seed)
                logger.info(f"    파라미터 수: MLP probe {info['n_params']:,}  /  복원기 g {n_g:,}")
                torch.save(m.state_dict(), out / "weights" / f"mlpprobe_{tag}__s{a.seed}.pt")
                save("MLPu_on_u", m, "u", dict(seconds=round(time.time() - t0), **info))
                del m

            if any(k in todo for k in METHODS_OF["ref_std"]):
                ck = out / "weights" / f"stdprobe_{base_of(tag)}__PfStd__s{a.seed}.pt"   # E_f는 view와 무관 → 인코더당 한 번
                info_p = ck.with_suffix(".json")
                if ck.exists() and info_p.exists():
                    m = StdLinearProbe(emb_dim, L).to(device)
                    m.load_state_dict(torch.load(ck, map_location=device, weights_only=True))
                    m.eval()
                    info = json.load(open(info_p, encoding="utf-8"))
                    logger.info(f"  PfStd: 이 인코더에서 이미 학습한 probe 사용 ({ck})")
                else:
                    logger.info("  PfStd 학습 (E_f, 표준화 + L2 로지스틱 회귀, 선택은 val E_f AUROC)")
                    t0 = time.time()
                    m, info = fit_logreg(X[("f", "train")], Y["train"], X[("f", "val")], y_va, label_cols, a.lambdas,
                                         device, a.lbfgs_iter)
                    info["seconds"] = round(time.time() - t0)
                    torch.save(m.state_dict(), ck)
                    with open(info_p, "w", encoding="utf-8") as f:
                        json.dump(info, f, indent=1)
                for rep in ("f", "u", "r"):
                    name = f"PfStd_on_{'r_mlp' if rep == 'r' else rep}"
                    if name in todo:
                        save(name, m, rep, info)
                del m

            del X, Y, pf
            if device.type == "cuda":
                torch.cuda.empty_cache()
            logger.info(f"---- {tag} 끝 ({(time.time() - t_cond) / 60:.1f}분)")

    collect(a, out)
    logger.removeHandler(fh)
    fh.close()


def collect(a, out):
    runs = [json.load(open(f, encoding="utf-8")) for f in sorted((out / "results").glob("*.json"))]
    runs = [r for r in runs if r["seed"] == a.seed]
    if not runs:
        return
    tags = sorted({r["tag"] for r in runs}, key=lambda t: (base_of(t), int(t.rsplit("_nv", 1)[1])))
    by = {(r["tag"], r["method"]): r for r in runs}
    mat = []
    print("\n평균 AUROC (test, 6개 라벨 평균)")
    print(f"  {'tag':<34}" + "".join(f"{c:>16}" for c in COLS))
    for tag in tags:
        row = dict(tag=tag, encoder=by[(tag, next(m for (t, m) in by if t == tag))]["base"],
                   view=int(tag.rsplit("_nv", 1)[1]))
        refp = out / "preds" / f"{tag}__ref_test.npz"
        if refp.exists():
            d = np.load(refp)
            lc = [str(x) for x in d["label_cols"]]
            row["Pf_on_f"] = round(mean_auroc(d["p_full"], d["y"], lc)[0], 4)
            row["Pf_on_u"] = round(mean_auroc(d["p_under"], d["y"], lc)[0], 4)
        for c in COLS:
            row[c] = round(by[(tag, c)]["auroc"], 4) if (tag, c) in by else ""
        r = by.get((tag, "PuStd_on_u"))
        row["PuStd_lambda"] = r["selected_lambda"] if r else ""
        r = by.get((tag, "MLPu_on_u"))
        row["MLPu_wd"] = r["selected_weight_decay"] if r else ""
        row["MLPu_best_epoch"] = r["best_epoch"] if r else ""
        row["MLPu_params"] = r["n_params"] if r else ""
        row["g_params"] = r["restorer_params"] if r else ""
        mat.append(row)
        print(f"  {tag:<34}" + "".join(f"{row[c]:>16}" if row[c] == "" else f"{row[c]:>16.4f}" for c in COLS))
    write_csv(os.path.join(a.csv_dir, "results_probe_controls_matrix.csv"), mat)
    if a.B <= 0:
        return

    rows = []
    for tag in tags:
        methods = {m: [a.seed] for (t, m) in by if t == tag}
        t0 = time.time()
        res, S = bootstrap_tag(str(out), tag, methods, a.B, 42, 100)
        v, enc = int(tag.rsplit("_nv", 1)[1]), base_of(tag)
        for m, (pt, bt) in res.items():
            lo, hi = ci(bt)
            rows.append(dict(encoder=enc, view=v, condition={"E_f": "Pf_on_f", "E_u": "Pf_on_u"}.get(m, m),
                             n_studies=S, auroc=round(pt, 4), auroc_lo=round(lo, 4), auroc_hi=round(hi, 4)))
        for refm, others in COMPARE.items():
            if refm not in res:
                continue
            for m in others:
                if m not in res:
                    continue
                dlt, db = res[refm][0] - res[m][0], res[refm][1] - res[m][1]
                se, p_z, _ = p_two_sided(dlt, db)
                if se == 0:
                    p_z = 1.0 if dlt == 0 else 0.0
                dlo, dhi = ci(db)
                rows.append(dict(encoder=enc, view=v, condition=m, n_studies=S, ref=refm, auroc=round(res[m][0], 4),
                                 auroc_ref=round(res[refm][0], 4), delta_ref_minus=round(dlt, 4),
                                 delta_lo=round(dlo, 4), delta_hi=round(dhi, 4), delta_se=round(se, 5), p_z=p_z))
        print(f"bootstrap {tag}: B={a.B} ({time.time() - t0:.0f}s)")
    tested = [r for r in rows if "p_z" in r]
    for r, p in zip(tested, holm([r["p_z"] for r in tested])):
        r["p_holm"] = p
    write_csv(os.path.join(a.csv_dir, "results_probe_controls_bootstrap.csv"), rows)
    print(f"\nΔ = AUROC(기준) − AUROC(조건), 검사 단위 paired bootstrap 95% CI, Holm ({len(tested)}개 비교)")
    print("  Δ > 0 이면 기준(복원 경로)이 높고, Δ < 0 이면 대조군이 높다")
    for r in tested:
        print(f"  {r['encoder']:<24}{r['view']:>4}-view  {r['ref']:<15} − {r['condition']:<15} "
              f"{r['auroc_ref']:.4f} − {r['auroc']:.4f} = {r['delta_ref_minus']:+.4f} "
              f"[{r['delta_lo']:+.4f}, {r['delta_hi']:+.4f}]  p_holm={r['p_holm']:.3g}")


if __name__ == "__main__":
    main()
