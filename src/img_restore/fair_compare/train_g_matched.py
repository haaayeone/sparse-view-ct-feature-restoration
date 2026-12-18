"""
train_g_matched.py — g(residual MLP)를 U-Net과 "같은 학습 데이터"로 다시 학습한다. (재투고용 새 코드)

왜: 픽셀 손실 U-Net은 make_pairs.py가 뽑은 train 3,000 study(약 10.4만 장)로 학습했고, 제출본의 g는 전체 train
(52.6만 장)으로 학습했다. 데이터 양이 다르면 "g가 이긴 건 데이터가 많아서"라는 반론을 막을 수 없으므로,
g를 U-Net과 정확히 같은 slice로 다시 학습해 비교한다.

무엇이 같은가
  - 학습 slice: /data0/hayeon/img_pairs/train_ids.csv 의 slice 그대로 (U-Net 학습 영상 쌍과 같은 slice)
  - 선택용 val slice: 같은 폴더의 val_ids.csv (300 study, U-Net의 best 에폭 선택에 쓴 것과 같음). --full_val 이면 전체 val
  - 모델·레시피·선택 규칙·프로브·테스트 세트: compare_restorers.py 의 method "mlp"와 완전히 같음
    (그 파일의 함수를 import 해서 그대로 호출. 기존 파일은 수정하지 않음)

기존 결과와 섞이지 않게
  - 출력 폴더는 compare_fair/ (기존 compare/ 는 읽기만 함)
  - tag 끝에 _unet3k 를 붙임: compare_fair/preds/medsiglip_after_r360_nv6_unet3k__mlp__s42_test.npz
  - 테스트 slice 순서가 compare/preds/{tag}__ref_test.npz 와 같은지 확인하고, 다르면 멈춤
    (paired_bootstrap.py 가 기존 g·U-Net 예측과 같은 순서로 짝지어 비교하기 때문)

실행 위치: 서버, 저장소 루트(~/hayeon/ich_cf_clean). GPU. 조건당 데이터 로딩 수 분 + 학습 수 분 (측정 전).
Usage:
  conda activate hayeon && cd ~/hayeon/ich_cf_clean
  python img_restore/fair_compare/train_g_matched.py configs/medsiglip_after/train_medsiglip_after_nv{6,23,90}.yaml --seeds 42 --save_weights
  # 동작 확인: --epochs 2 --out_dir compare_fair_smoke
"""
import argparse
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)                                             # weights/ 등 상대 경로를 저장소 루트 기준으로

import compare_restorers as CR                             # noqa: E402  (기존 코드, 수정 없이 함수만 사용)
from data import CTFeatureMapDataset                       # noqa: E402
from probe import LinearProbe                              # noqa: E402
from train_diffusion import load_to_ram, get_probs         # noqa: E402
from utils import get_config                               # noqa: E402

logger = CR.logger
SUFFIX = "_unet3k"


def subset_df(df, pairs_dir, full_val):
    df = df.copy()
    df["slice_id"] = df["slice_id"].astype(str)
    keep = {"train": set(pd.read_csv(Path(pairs_dir) / "train_ids.csv")["slice_id"].astype(str))}
    if not full_val:
        keep["val"] = set(pd.read_csv(Path(pairs_dir) / "val_ids.csv")["slice_id"].astype(str))
    m = np.ones(len(df), bool)
    for split, ids in keep.items():
        is_s = (df["split"] == split).values
        m &= ~is_s | df["slice_id"].isin(ids).values
        found = int((is_s & df["slice_id"].isin(ids).values).sum())
        logger.info(f"  {split}: {split}_ids.csv {len(ids):,}장 중 master csv에서 찾은 것 {found:,}장")
        if found < len(ids):
            logger.info(f"  ※ {len(ids) - found:,}장은 master csv의 {split}에 없음 (확인 필요)")
    return df[m].reset_index(drop=True)


def run(cfg_path, a):
    opt = get_config(cfg_path)
    base_tag, pooling = opt.tag, getattr(opt, "pooling", "none")
    tag = base_tag + SUFFIX + ("_fullval" if a.full_val else "")
    label_cols = getattr(opt, "label_cols", CR.LABELS_DEFAULT)
    out = Path(a.out_dir)
    for sub in ("results", "preds", "weights", "logs"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    jobs = [s for s in a.seeds if not CR.done(out, tag, "mlp", s)]
    if not jobs:
        logger.info(f"---- skip {tag} (결과 있음: {out}/results)")
        return

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    fh = logging.FileHandler(out / "logs" / f"g_matched_{tag}_{stamp}.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s - %(message)s", "%m/%d/%Y %H:%M:%S"))
    logger.addHandler(fh)
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        use_amp = device.type == "cuda" and not a.no_amp
        hp = dict(T=int(getattr(opt, "diffusion_T", 100)), hidden=int(getattr(opt, "diffusion_hidden", 1024)),
                  depth=int(getattr(opt, "diffusion_depth", 4)),
                  epochs=int(a.epochs or getattr(opt, "diffusion_epochs", 200)),
                  lr=float(getattr(opt, "diffusion_lr", 1e-4)), wd=float(getattr(opt, "diffusion_wd", 1e-4)),
                  bs=int(getattr(opt, "diffusion_batch", 256)), ema=float(getattr(opt, "diffusion_ema_decay", 0.999)))
        logger.info(f"==== {tag}  config={cfg_path}  seeds={jobs}  device={device}  amp={use_amp}\n     hp={hp}"
                    f"  pairs_dir={a.pairs_dir}  full_val={a.full_val}")

        df = subset_df(pd.read_csv(opt.csv_path), a.pairs_dir, a.full_val)
        ds = {s: CTFeatureMapDataset(df, opt.full_feature_dir, opt.under_feature_dir, label_cols, s, pooling)
              for s in ("train", "val", "test")}
        data = {}
        for s in ("train", "val", "test"):
            logger.info(f"Loading {s} ({len(ds[s]):,} slices, {ds[s].df[a.study_col].nunique():,} studies)...")
            data[s] = load_to_ram(ds[s], num_workers=a.num_workers)
        (tr_f, tr_u, _), (va_f, va_u, _), (te_f, te_u, te_Y) = data["train"], data["val"], data["test"]

        # 테스트 순서 확인: 기존 compare/preds 의 기준 파일과 slice 순서가 같아야 짝지은 비교가 성립
        ref_old = Path(a.ref_dir) / f"{base_tag}__ref_test.npz"
        if not ref_old.exists():
            raise SystemExit(f"기준 파일 없음: {ref_old}")
        old_ids = np.load(ref_old, allow_pickle=True)["slice_id"].astype(str)
        new_ids = ds["test"].df["slice_id"].astype(str).values
        if len(old_ids) != len(new_ids) or not np.array_equal(old_ids, new_ids):
            raise SystemExit("테스트 slice 순서가 compare/preds 기준 파일과 다름 → 짝지은 비교 불가, 중단")
        logger.info(f"테스트 순서 확인: {ref_old} 와 {len(new_ids):,}장 모두 같은 순서 (OK)")

        emb_dim = tr_f.size(1)
        if device.type == "cuda":
            tr_f, tr_u = tr_f.half().to(device), tr_u.half().to(device)

        probe_ckpt = f"weights/linprobe_{base_tag}_{pooling}.best.pt"
        probe = LinearProbe(emb_dim, len(label_cols)).to(device)
        probe.load_state_dict(torch.load(probe_ckpt, map_location=device, weights_only=True))
        probe.eval()
        y_test = te_Y.numpy().astype(np.uint8)
        p_full = get_probs(probe, te_f, device).astype(np.float32)
        p_under = get_probs(probe, te_u, device).astype(np.float32)
        per_f, per_u = CR.auroc_per_label(p_full, y_test, label_cols), CR.auroc_per_label(p_under, y_test, label_cols)
        cos_u = CR.cos_per_slice(te_f, te_u).numpy().astype(np.float32)
        ctx = dict(tag=tag, out=out, probe=probe, device=device, label_cols=label_cols, y_test=y_test,
                   te_f=te_f, va_f=va_f, cos_u=cos_u, per_f=per_f, per_u=per_u,
                   auroc_f=float(np.nanmean(list(per_f.values()))), auroc_u=float(np.nanmean(list(per_u.values()))))
        logger.info(f"probe={probe_ckpt}  train_N={tr_f.size(0):,}  val_N={va_f.size(0):,}  test_N={te_f.size(0):,}  "
                    f"AUROC E_f={ctx['auroc_f']:.4f}  E_u={ctx['auroc_u']:.4f}")
        ref_new = out / "preds" / f"{tag}__ref_test.npz"
        if not ref_new.exists():
            np.savez_compressed(ref_new, slice_id=new_ids, study_id=ds["test"].df[a.study_col].astype(str).values,
                                label_cols=np.array(label_cols), y=y_test, p_full=p_full, p_under=p_under, cos_u=cos_u)
        base = dict(encoder_tag=base_tag, config=cfg_path, emb_dim=emb_dim, train_N=int(tr_f.size(0)),
                    val_N=int(va_f.size(0)), train_subset=str(Path(a.pairs_dir) / "train_ids.csv"),
                    val_subset="full" if a.full_val else str(Path(a.pairs_dir) / "val_ids.csv"), hp=hp, amp=use_amp)

        model = CR.build_model("mlp", emb_dim, hp).to(device)
        for s in jobs:
            logger.info(f"\n---- {tag}  method=mlp  seed={s}")
            variants, curves, n_params, secs = CR.train_learned("mlp", tr_f, tr_u, va_f, va_u, emb_dim, hp, s,
                                                                device, use_amp)
            sd, ep, val, rule = variants["mlp"]
            model.load_state_dict(sd)
            res, p_rest, cos_r = CR.evaluate(CR.restore(model, "mlp", te_u, hp["T"], device),
                                             CR.restore(model, "mlp", va_u, hp["T"], device), ctx)
            CR.save_result(ctx, "mlp", s, res, p_rest, cos_r,
                           dict(base, selection=rule, best_epoch=ep, best_value=val, n_params=n_params,
                                seconds=secs, curves=curves))
            logger.info(f"  학습 {secs / 60:.1f}분, best epoch {ep}")
            if a.save_weights:
                torch.save({k: t.half() for k, t in sd.items()}, out / "weights" / f"{tag}__mlp__s{s}.pt")
        logger.info(f"==== done {tag}")
    finally:
        logger.removeHandler(fh)
        fh.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("configs", nargs="+", help="train yaml (compare_restorers.py와 같은 것)")
    ap.add_argument("--pairs_dir", default="/data0/hayeon/img_pairs", help="make_pairs.py 출력 (train_ids.csv, val_ids.csv)")
    ap.add_argument("--full_val", action="store_true", help="선택용 val을 전체 val로 (기본: U-Net과 같은 300 study)")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    ap.add_argument("--out_dir", default="compare_fair")
    ap.add_argument("--ref_dir", default="compare/preds", help="기존 기준 파일 위치 (읽기만)")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--study_col", default="study_id")
    ap.add_argument("--no_amp", action="store_true")
    ap.add_argument("--save_weights", action="store_true")
    ap.add_argument("--num_workers", type=int, default=8)
    a = ap.parse_args()
    for c in a.configs:
        run(c, a)


if __name__ == "__main__":
    main()
