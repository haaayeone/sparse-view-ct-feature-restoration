"""
make_pairs.py — 이미지 복원기 학습용 (sparse FBP, 기준 360-view FBP) 영상 쌍을 만든다.

원고 파이프라인과 같은 함수·같은 순서를 쓴다:
  DICOM → preprocess_dicom ([0,1] HU-proxy) → 256×256 → Radon → view 선택 → FBP(ramp) → 음수만 clip
(extraction_3ch/windowing.py reconstruct_hu_proxy 와 같은 결과. 윈도우는 적용하지 않고 proxy 스케일로 저장.)
속도를 위해 0.5° 격자(360각) 사이노그램을 한 번만 계산하고, 1° 격자는 그 짝수 번째 열을 쓴다
(Radon 투영은 각도별로 독립이므로 값이 같다). --verify 로 reconstruct_hu_proxy 와 일치하는지 먼저 확인할 것.

용량: 슬라이스당 256×256 uint16 = 128 KB. 전체 train(52.6만 장)은 view 수 하나에 67 GB라서
기본값은 study를 부분 추출한다 (train 3,000 · val 300 study ≈ 10.4만 · 1.0만 장, 배열 하나에 약 13 GB · 1.3 GB).
test 영상은 저장하지 않는다 (extract_unet_features.py 가 재구성 → U-Net → 인코더를 한 번에 처리).

저장 (--out_dir):
  {split}_ids.csv              slice_id, study_id (배열의 행 순서)
  {split}_ref360.u16.npy       (N, 256, 256) uint16, 값 = round(proxy × 30000)
  {split}_nv{V}.u16.npy        view 수마다 하나

실행 위치: 서버 (CPU만 사용, 저장소 루트).
Usage (서버):
  conda activate hayeon
  cd ~/hayeon/ich_cf_clean
  python img_restore/make_pairs.py --verify 8                       # 일치 확인만 (수 초)
  python img_restore/make_pairs.py --views 6 23 90 --workers 44 --out_dir /data0/hayeon/img_pairs
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

SCALE = 30000.0          # uint16 저장 배율: proxy 1.0 → 30000 (최대 약 2.18, 간격 ≈ 0.1 HU)
N_REF = 360


def to_u16(x):
    return np.clip(np.rint(x * SCALE), 0, 65535).astype(np.uint16)


def recon_all(filepath, views, radon_size=256):
    """한 슬라이스 → {'ref360': img, 6: img, ...} (float32, proxy 스케일). reconstruct_hu_proxy 와 같은 절차."""
    import pydicom
    from skimage.transform import radon, iradon, resize as sk_resize
    from extraction.sparse_ct import preprocess_dicom, ANGLES_FULL, sparse_view_indices
    try:
        pydicom.config.settings.reading_validation_mode = pydicom.config.IGNORE
    except Exception:
        pass
    img = preprocess_dicom(pydicom.dcmread(filepath))
    small = sk_resize(img, (radon_size, radon_size), anti_aliasing=True).astype(np.float32)
    th = np.linspace(0.0, 180.0, N_REF, endpoint=False)
    sino = radon(small, theta=th, circle=True)
    out = {"ref360": np.clip(iradon(sino, theta=th, circle=True, filter_name="ramp"), 0.0, None).astype(np.float32)}
    sino_1deg = sino[:, ::2]                                    # 0.5° 격자의 짝수 열 = 1° 격자(ANGLES_FULL)
    for v in views:
        idx = sparse_view_indices(v)
        rec = iradon(sino_1deg[:, idx], theta=ANGLES_FULL[idx], circle=True, filter_name="ramp")
        out[v] = np.clip(rec, 0.0, None).astype(np.float32)
    return out


def _work(task):
    i, fp, views, rs = task
    try:
        r = recon_all(fp, views, rs)
        return i, {k: to_u16(v) for k, v in r.items()}, None
    except Exception as e:  # noqa: BLE001
        return i, None, repr(e)[:150]


def verify(df, views, n, rs):
    import pydicom
    from extraction.sparse_ct import preprocess_dicom
    from extraction_3ch.windowing import reconstruct_hu_proxy
    worst = 0.0
    for fp in df.sample(n, random_state=0)["filepath"]:
        mine = recon_all(fp, views, rs)
        img = preprocess_dicom(pydicom.dcmread(fp))
        for k, m in mine.items():
            ref = reconstruct_hu_proxy(img, radon_size=rs, n_views=N_REF if k == "ref360" else k)
            worst = max(worst, float(np.abs(ref - m).max()))
    print(f"reconstruct_hu_proxy 와의 최대 절대 차이 ({n}장, views={views}+ref360): {worst:.3e}  (proxy 단위, 1e-4 ≈ 0.3 HU)")
    print("OK" if worst < 1e-4 else "!! 차이가 큼 — 저장하지 말고 원인 확인")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--master_csv", default="/data0/hayeon/master_df.csv")
    ap.add_argument("--out_dir", default="/data0/hayeon/img_pairs")
    ap.add_argument("--views", nargs="+", type=int, default=[6, 23, 90])
    ap.add_argument("--n_train_studies", type=int, default=3000, help="0이면 전체")
    ap.add_argument("--n_val_studies", type=int, default=300, help="0이면 전체")
    ap.add_argument("--study_col", default="study_id")
    ap.add_argument("--seed", type=int, default=0, help="study 부분 추출 seed")
    ap.add_argument("--radon_size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 8) - 4))
    ap.add_argument("--verify", type=int, default=0, help="N장으로 reconstruct_hu_proxy 와 비교만 하고 끝냄")
    a = ap.parse_args()

    df = pd.read_csv(a.master_csv)
    if a.verify:
        verify(df[df["split"] == "val"], a.views, a.verify, a.radon_size)
        return
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rs = a.radon_size
    for split, n_st in (("train", a.n_train_studies), ("val", a.n_val_studies)):
        d = df[df["split"] == split]
        studies = np.sort(d[a.study_col].unique())
        if n_st and n_st < len(studies):
            studies = np.random.default_rng(a.seed).choice(studies, n_st, replace=False)
        d = d[d[a.study_col].isin(set(studies))].reset_index(drop=True)
        ids_path = out / f"{split}_ids.csv"
        if ids_path.exists():
            old = pd.read_csv(ids_path)
            assert list(old["slice_id"]) == list(d["slice_id"]), f"{ids_path}의 슬라이스 목록이 지금 설정과 다름 (다른 --out_dir 사용)"
        else:
            d[["slice_id", a.study_col]].rename(columns={a.study_col: "study_id"}).to_csv(ids_path, index=False)
        N = len(d)
        keys = ["ref360"] + list(a.views)
        name = lambda k: out / (f"{split}_ref360.u16.npy" if k == "ref360" else f"{split}_nv{k}.u16.npy")
        todo = [k for k in keys if not name(k).exists()]
        if not todo:
            print(f"[{split}] 이미 있음: {keys}"); continue
        views = [k for k in todo if k != "ref360"]
        print(f"[{split}] {len(studies):,} study, {N:,} 슬라이스 → {todo}")
        tmp = {k: np.lib.format.open_memmap(str(name(k)) + ".tmp", mode="w+", dtype=np.uint16, shape=(N, rs, rs)) for k in todo}
        failed = []
        tasks = ((i, fp, views, rs) for i, fp in enumerate(d["filepath"]))
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            for n_done, (i, res, err) in enumerate(pool.map(_work, tasks, chunksize=16), 1):
                if res is None:
                    failed.append((d["slice_id"][i], err))
                else:
                    for k in todo:
                        tmp[k][i] = res[k]
                if n_done % 5000 == 0:
                    print(f"  {n_done:,} / {N:,}", flush=True)
        for k in todo:
            tmp[k].flush(); del tmp[k]
            os.replace(str(name(k)) + ".tmp", name(k))
        print(f"[{split}] 완료. 실패 {len(failed)}장" + (f" (예: {failed[:3]})" if failed else ""))
        if failed:
            pd.DataFrame(failed, columns=["slice_id", "error"]).to_csv(out / f"{split}_failed.csv", index=False)


if __name__ == "__main__":
    main()
