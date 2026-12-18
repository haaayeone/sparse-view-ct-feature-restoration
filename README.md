# Feature-Space Restoration of Sparse-View CT Embeddings

Code and results for *Feature-Space Restoration of Sparse-View CT Embeddings from
Frozen Encoders for Intracranial Hemorrhage Classification*.

A small residual network corrects the embedding a frozen encoder produces from a
sparse-view CT reconstruction, moving it toward the embedding of the 360-view
reference. The encoder is never fine-tuned and one linear probe, trained on
reference embeddings, is applied unchanged to all three representations, so any
recovered performance comes from the restored embedding rather than a retrained
classifier.

---

## Repository layout

```
src/
  extraction/          DICOM -> HU proxy, sparse-view simulation (Radon/FBP)
  extraction_3ch/      three-window input, encoder forward pass
  pooling/             pooled embedding from feature maps
  probe/               linear probe
  diffusion/           cold-diffusion restorer
  data/  utils/
  configs/             per-encoder, per-projection-count YAML
  analysis/            bootstrap, figures
  experiments/
    probe_variants/          probe refit comparison (Table 5)
    unconditioned_diffusion/ conditioning-free variant (Table 4)
  img_restore/         image-domain comparison (Tables 7 and 8, Figs. S2 and S3)
    unet.py, train_unet.py     post-processing U-Net, pixel or embedding loss
    make_pairs.py              sparse-view / 360-view FBP image pairs
    diff_encoder.py            differentiable preprocessing for the embedding loss
    tv_tune.py                 weight selection for TV post-processing
    extract_unet_features.py   restored image -> frozen encoder -> embedding
    make_unet_preds.py         fixed-probe predictions for the restored embeddings
    show_restored.py           restored-image previews with PSNR and SSIM
    fair_compare/              matched-data g, hybrid, paired bootstrap, cost, example figure
    curves/                    training and validation loss of the U-Nets (Fig. S2)
  train_diffusion.py   restorer + probe training
  compare_restorers.py restorer comparison under one recipe
  collect_*.py         aggregate run outputs into CSV
  run_eval.py

results/               the numbers behind each table (see results/README.md)
```

## Requirements

Python 3.10+, PyTorch, numpy, pandas, scikit-image, pydicom, timm,
transformers. GPU needed for training; the analysis scripts are CPU-only.

## Data

RSNA 2019 Intracranial Hemorrhage Detection, from Kaggle:
<https://www.kaggle.com/competitions/rsna-intracranial-hemorrhage-detection>

Not redistributed here. Encoder weights are not redistributed either — they are
pulled from their original sources and carry their own licences, MedSigLIP in
particular.

## Reproducing the pipeline

```bash
# 1. extract embeddings, per encoder and projection count
python src/extraction_3ch/run_extract_encoder_mp.py --config src/configs/medsiglip_after/<cfg>.yaml

# 2. train the probe on reference embeddings, then the restorer
python src/train_diffusion.py src/configs/medsiglip_after/<cfg>.yaml

# 3. compare restorers under one data/probe/selection recipe
python src/compare_restorers.py src/configs/medsiglip_after/<cfg>.yaml --seeds 42 43 44 --save_weights

# 4. study-level paired bootstrap with Holm correction
python src/analysis/bootstrap_study.py --pred_dir preds_mlp --B 2000 --out_dir results

# 5. image-domain comparison (MedSigLIP; 6, 23 and 90 views), run from src/
cd src
python img_restore/make_pairs.py --views 6 23 90 --out_dir <pairs_dir>
python img_restore/train_unet.py --loss pixel --views 6 --seed 42 --pairs_dir <pairs_dir>
python img_restore/tv_tune.py --views 6 23 90 --n 1000 --pairs_dir <pairs_dir>
python img_restore/extract_unet_features.py configs/medsiglip_after/extract_medsiglip_after_nv6.yaml \
    --unet_ckpt img_restore/runs/unet_pixel_nv6_s42/best.pt --output_dir <feat_dir>
python img_restore/make_unet_preds.py configs/medsiglip_after/train_medsiglip_after_nv6.yaml \
    --feat_dir <feat_dir> --name unet_pixel --seed 42
python img_restore/fair_compare/train_g_matched.py configs/medsiglip_after/train_medsiglip_after_nv6.yaml \
    --seeds 42 --save_weights --pairs_dir <pairs_dir>
python img_restore/fair_compare/paired_bootstrap.py --views 6 23 90 --B 2000
```

Step 5 is described in full, with the checks to run before each stage, in
`src/img_restore/README.md` and `src/img_restore/fair_compare/README.md`.

## Paper to code

| Paper | Produced by | Result file |
|---|---|---|
| Table 1 — data partition | `src/extraction/` split | — |
| Table 2 — AUROC, 5 encoders x 6 views | `collect_test_results.py` -> `analysis/bootstrap_study.py` | `results/table2_summary.csv` |
| Table 3 — per-label, MedSigLIP 6 views | `analysis/bootstrap_study.py` | `results/table3_tableS1_perlabel.csv` |
| Table 4 — restorer comparison | `compare_restorers.py`, `collect_restorers.py` | `results/table4_restorers.csv` |
| Table 5 — refit-probe baseline | `src/experiments/probe_variants/` | `results/table5_probe_matrix.csv` |
| Table 6 — study-level AUROC | `analysis/study_level_eval.py` | `results/table6_study_auroc.csv` |
| Table 7 — image-domain vs embedding-space restoration | `img_restore/`, `img_restore/fair_compare/paired_bootstrap.py` | — (not in this repository yet) |
| Table 8 — image fidelity and gap recovery | `img_restore/show_restored.py`, `img_restore/fair_compare/` | — (not in this repository yet) |
| Table S1 — per-label, all encoders | same as Table 3 | `results/table3_tableS1_perlabel.csv` |
| Table S2 — operating points | `analysis/study_level_eval.py` | `results/tableS2_tableS3_sens_at_spec.csv` |
| Table S3 — detected studies and sensitivity CIs | same as Table S2 | `results/tableS2_tableS3_sens_at_spec.csv` |
| Fig. 1 — pipeline | `analysis/` | — |
| Fig. 2 — FBP at each view count | `analysis/fig_window_channels.py` | — |
| Fig. 3 — AUROC vs views | `analysis/` | `results/table2_summary.csv` |
| Fig. 4 — t-SNE, cosine | `analysis/fig_tsne_mlp.py` | — |
| Fig. S1 — PSNR/SSIM vs views | `analysis/fig_views_psnr.py` | — |
| Fig. S2 — U-Net training curves | `img_restore/train_unet.py` | `src/img_restore/curves/` |
| Fig. S3 — restored-image examples | `img_restore/fair_compare/fig_examples.py` | — |
| Inference and training cost (Section 3.7) | `img_restore/fair_compare/cost_measure.py` | `src/img_restore/fair_compare/cost_nv6.json` |

## Protocol, in brief

- Reference 360 views; sparse 180, 90, 45, 23, 12, 6, each a subset of the
  reference sinogram.
- Five frozen encoders: MedSigLIP, SigLIP, DINOv2, ResNet50, DenseNet121.
- Probe: one fully connected layer, unweighted BCE, AdamW 1e-4 / 1e-4, batch 256,
  up to 200 epochs, early stopping on validation mean AUROC every 20 epochs.
- Restorer: four post-normalisation SwiGLU residual blocks of width 1024, trained
  per encoder and projection count, MSE on the embedding shift, EMA 0.999.
- Inference: paired study-level bootstrap, 3,262 test studies, 2,000 resamples,
  Holm correction across 180 label-level comparisons.
- Seeds 42, 43, 44 for the network restorers.
- Image-domain comparison: post-processing U-Net (pixel loss at 6, 23 and 90
  views; embedding loss at 6 views) and TV post-processing, trained on 3,000
  studies; the matched-data restorer gm is trained on the same studies.

## Licence

MIT — see `LICENSE`. Encoder weights are not covered: they are pulled from
their original sources and carry their own terms.

If you use this code, please cite the paper.

## Citation

See `CITATION.cff` (added once the Zenodo DOI is issued).
