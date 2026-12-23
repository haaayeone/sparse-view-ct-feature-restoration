"""
extract_unet_features.py — 재구성 → U-Net 복원 → 윈도우 → frozen 인코더 → 임베딩 저장.

extraction_3ch/run_extract_encoder_mp.py 와 같은 절차에 U-Net 단계 하나만 끼워 넣은 것이다
(같은 preprocess_dicom · reconstruct_hu_proxy · window_to_pil · extractor). 저장 형식도 같아서
(output_dir/{split}/{slice_id}.npy, float16) 기존 평가 코드가 그대로 읽는다.

  --unet_ckpt none 으로 돌리면 U-Net 없이 기존 추출과 같은 결과가 나와야 한다 → 먼저 이것으로 일치 확인.

실행 위치: 서버 (GPU, 저장소 루트, tmux). test만이면 인코더당 40분–1시간 정도 예상(기존 추출 속도 기준, 측정 전).
Usage (서버):
  conda activate hayeon
  cd ~/hayeon/ich_cf_clean
  # 0) 일치 확인: U-Net 없이 200장 → 기존 feature_nv6 와 비교 (최대 차이 출력)
  python img_restore/extract_unet_features.py configs/medsiglip_after/extract_medsiglip_after_nv6.yaml \
      --unet_ckpt none --limit 200 --output_dir <feat_dir>/_check_nv6 \
      --compare_dir <features_dir>/medsiglip_after/feature_nv6
  # 1) 복원 임베딩 추출 (test)
  python img_restore/extract_unet_features.py configs/medsiglip_after/extract_medsiglip_after_nv6.yaml \
      --unet_ckpt img_restore/runs/unet_pixel_nv6_s42/best.pt \
      --output_dir <feat_dir>/unet_pixel_s42/medsiglip_after/feature_nv6
  하이브리드(U-Net → g)까지 하려면 --splits train val test (오래 걸림).
  # 1-b) 각도 오프셋 시험 (2026-12-20): U-Net 없이, 시작 각도를 15° 옮긴 sparse-view 임베딩 (test)
  python img_restore/extract_unet_features.py configs/medsiglip_after/extract_medsiglip_after_nv6.yaml \
      --unet_ckpt none --angle_offset 15 --output_dir <feat_dir>/offset15/medsiglip_after/feature_nv6
  # 2) TV 후처리 기준선 (U-Net 대신 Chambolle TV; 가중치는 tv_tune.py 가 고른 것)
  python img_restore/extract_unet_features.py configs/medsiglip_after/extract_medsiglip_after_nv6.yaml \
      --unet_ckpt none --tv_weights img_restore/tv/tv_weights.json \
      --output_dir <feat_dir>/tv/medsiglip_after/feature_nv6
"""
import argparse
import os
import sys
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import get_config                                              # noqa: E402
from extraction_3ch.windowing import parse_windows, window_to_pil         # noqa: E402
from extraction_3ch.run_extract_encoder_mp import build_extractor         # noqa: E402


def reconstruct_offset(image_2d, radon_size, n_views, offset_deg):
    """(2026-12-20 추가) 각도 오프셋 시험용. reconstruct_hu_proxy 의 sparse 경로(n_views ≤ 180)와 같은 절차에서
    고르는 view만 offset_deg(정수, 1° 격자)만큼 옮긴다. 예: 6 view, 15° → 15, 45, 75, 105, 135, 165°.
    옮긴 각도도 1° 격자 위에 있으므로 기준(360 view, 0.5° 격자) 사이노그램의 부분집합이다. offset 0이면 원래와 같다."""
    from skimage.transform import radon, iradon, resize as sk_resize
    from extraction.sparse_ct import ANGLES_FULL, N_ANGLES_FULL, sparse_view_indices
    small = sk_resize(image_2d, (radon_size, radon_size), anti_aliasing=True).astype(np.float32)
    sino_full = radon(small, theta=ANGLES_FULL, circle=True)
    idx = np.sort((sparse_view_indices(n_views) + int(offset_deg)) % N_ANGLES_FULL)
    recon = iradon(sino_full[:, idx], theta=ANGLES_FULL[idx], circle=True, filter_name="ramp")
    return np.clip(recon, 0.0, None).astype(np.float32)


def _recon(task):
    sid, sp, fp, nv, rs, tvw, off = task
    try:
        import pydicom
        from extraction.sparse_ct import preprocess_dicom
        from extraction_3ch.windowing import reconstruct_hu_proxy
        try:
            pydicom.config.settings.reading_validation_mode = pydicom.config.IGNORE
        except Exception:
            pass
        img = preprocess_dicom(pydicom.dcmread(fp))
        rec = reconstruct_offset(img, rs, nv, off) if off else reconstruct_hu_proxy(img, radon_size=rs, n_views=nv)
        if tvw:
            from tv_tune import tv
            rec = tv(rec, tvw)
        return sid, sp, rec, None
    except Exception as e:  # noqa: BLE001
        return sid, sp, None, repr(e)[:150]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config", help="sparse 추출 yaml (configs/<enc>/extract_*_nv<V>.yaml)")
    ap.add_argument("--unet_ckpt", required=True, help="train_unet.py 의 best.pt, 또는 none")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--tv_weights", default=None, help="tv_tune.py 의 tv_weights.json. 주면 재구성 뒤 TV 후처리를 적용 (--unet_ckpt none 과 함께)")
    ap.add_argument("--angle_offset", type=int, default=0,
                    help="sparse view의 시작 각도를 이만큼(도, 정수) 옮겨 재구성. 0이면 원고와 같은 각도 (기존 동작 그대로)")
    ap.add_argument("--splits", nargs="+", default=["test"])
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--num_workers", type=int, default=max(1, (os.cpu_count() or 8) - 4))
    ap.add_argument("--limit", type=int, default=0, help="동작 확인용: 처음 N장만")
    ap.add_argument("--compare_dir", default=None, help="같은 slice의 기존 임베딩 폴더와 최대 차이를 출력")
    a = ap.parse_args()
    opt = get_config(a.config)
    device = torch.device("cuda")
    nv, rs = getattr(opt, "n_views", None), getattr(opt, "radon_size", 256)
    windows = parse_windows(getattr(opt, "windows", None))
    if a.angle_offset:
        assert nv is not None and nv <= 180, "--angle_offset 은 sparse 조건(n_views ≤ 180)에서만 쓴다"
        from extraction.sparse_ct import sparse_view_indices
        print(f"각도 오프셋 {a.angle_offset}°: view 각도 {sorted(((sparse_view_indices(nv) + a.angle_offset) % 180).tolist())[:8]}"
              + (" …" if nv > 8 else "") + f"  (원래 {sparse_view_indices(nv).tolist()[:8]}" + (" …)" if nv > 8 else ")"))
    out = Path(a.output_dir)
    for sp in a.splits:
        (out / sp).mkdir(parents=True, exist_ok=True)

    tvw = 0.0
    if a.tv_weights:
        import json
        assert a.unet_ckpt.lower() == "none", "--tv_weights 는 --unet_ckpt none 과 함께 쓴다"
        tvw = float(json.load(open(a.tv_weights))[str(nv)]["weight"])
        print(f"TV 후처리: weight={tvw:g} (nv{nv})")
    unet = None
    if a.unet_ckpt.lower() != "none":
        from unet import ArtifactUNet
        ck = torch.load(a.unet_ckpt, map_location=device, weights_only=False)
        assert ck["args"]["views"] == nv, f"U-Net은 {ck['args']['views']} view로 학습, config는 {nv} view"
        unet = ArtifactUNet(base=ck.get("base", 64)).to(device).eval()
        unet.load_state_dict(ck["model"])
        print(f"U-Net: {a.unet_ckpt}  (epoch {ck['epoch']}, {ck['select']}={ck['val']:.6f})")
    extractor = build_extractor(opt.encoder, device, getattr(opt, "model_id", None))

    df = pd.read_csv(opt.master_csv)
    df = df[df["split"].isin(a.splits)]
    done = {f.stem for f in out.glob("*/*.npy")}
    todo = df[~df["slice_id"].isin(done)]
    if a.limit:
        todo = todo.head(a.limit)
    print(f"대상 {len(todo):,}장 (완료 {len(done):,})  encoder={opt.encoder}  n_views={nv}  → {out}")
    tasks = iter([(r.slice_id, r.split, r.filepath, nv, rs, tvw, a.angle_offset) for r in todo.itertuples()])

    meta, recs, failed, n_done = [], [], [], 0

    @torch.no_grad()
    def flush():
        nonlocal n_done
        if not recs:
            return
        arr = np.stack(recs)
        if unet is not None:
            x = torch.from_numpy(arr)[:, None].to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y = unet(x)
            arr = y.float().clamp(min=0.0)[:, 0].cpu().numpy()          # 재구성과 같게 음수만 clip
        embs = extractor.extract_batch([window_to_pil(r, windows) for r in arr])
        for (sid, sp), e in zip(meta, embs):
            tmp = out / sp / f".{sid}.tmp.npy"
            np.save(str(tmp), e)
            os.replace(tmp, out / sp / f"{sid}.npy")
        n_done += len(meta)
        if n_done % (a.batch_size * 50) == 0:
            print(f"  {n_done:,} / {len(todo):,}", flush=True)
        meta.clear(); recs.clear()

    maxq = max(a.num_workers * 3, 32)
    with ProcessPoolExecutor(max_workers=a.num_workers) as pool:
        inflight = {pool.submit(_recon, t) for _, t in zip(range(maxq), tasks)}
        while inflight:
            fin, inflight = wait(inflight, return_when=FIRST_COMPLETED)
            inflight = set(inflight)
            for fut in fin:
                nt = next(tasks, None)
                if nt is not None:
                    inflight.add(pool.submit(_recon, nt))
                sid, sp, rec, err = fut.result()
                if rec is None:
                    failed.append((sid, err)); continue
                meta.append((sid, sp)); recs.append(rec)
                if len(recs) >= a.batch_size:
                    flush()
        flush()
    print(f"완료 {n_done:,}장, 실패 {len(failed)}장" + (f" (예: {failed[:3]})" if failed else ""))

    if a.compare_dir:
        worst, cos = 0.0, []
        for r in todo.itertuples():
            p_new, p_old = out / r.split / f"{r.slice_id}.npy", Path(a.compare_dir) / r.split / f"{r.slice_id}.npy"
            if p_new.exists() and p_old.exists():
                e1, e0 = np.load(p_new).astype(np.float32), np.load(p_old).astype(np.float32)
                worst = max(worst, float(np.abs(e1 - e0).max()))
                cos.append(float(e1 @ e0 / (np.linalg.norm(e1) * np.linalg.norm(e0) + 1e-12)))
        print(f"[compare] {len(cos)}장: 최대 절대 차이 {worst:.4e}, 코사인 최소 {min(cos):.6f}"
              + ("  (U-Net 없이 돌렸다면 거의 0 · 1.0 이어야 함. 배치 구성에 따른 bfloat16 오차는 허용)" if unet is None else ""))


if __name__ == "__main__":
    main()
