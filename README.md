# ADIP pipeline on SHREC 2022 (Pothole Mix)

Runs the ADIP pothole pipeline (**SegFormer → Step-3 features → CatBoost**) on the public SHREC 2022 / Pothole Mix
dataset, to show that the pipeline is not specific to PothRGBD.

The original ADIP code ([Sakina-Zehra/ADIP-Project](https://github.com/Sakina-Zehra/ADIP-Project), pinned to commit
`48fbadaccb05bb32326296adfe4a3fd031844651`) is **imported, not copied**: `step2c_segformer`, `step3_features`,
`step4_severity`, `step4b_severity_ml`, `step5_compare_all`, `pothole_common`, `dl_common`.

## What changes compared with PothRGBD, and why

| Stage | PothRGBD | SHREC 2022 | Reason |
|---|---|---|---|
| SegFormer input | RGB + relative depth | RGB | SHREC has no depth |
| SegFormer target | pothole mask | pothole mask (mask value 2) | same |
| SegFormer recipe | step2c | step2c, same model, loss, augmentation, optimiser, TTA, val-tuned threshold | same |
| Training length | 80 epochs × 646 images | same number of optimisation steps (≈20 epochs), same early-stopping patience in steps | train set is ≈4× larger |
| Features | step3 | step3 unchanged; depth/cm features are NaN | no depth |
| CatBoost target | human severity (1–3) | pothole present in the image (yes/no) | SHREC has no severity labels |
| CatBoost set-up | step4b | same grid, 5-fold CV, 5-seed bag, SHAP; Logloss, F1-optimal cut-point | binary target |
| CatBoost training data | train GT outlines | "calib" = 20% of official train, held out from SegFormer | features must come from SegFormer predictions on unseen images |

Splits: official SHREC train / val / test (3340 / 496 / 504). The "calib" part of train is stratified by source × pothole presence.

## Files

| File | Does | Runtime |
|---|---|---|
| `shrec_common.py` | paths, frozen splits, atomic writes, smoke mode | – |
| `s1_segformer.py` | SegFormer train (checkpoint every epoch, resumes) + predict | GPU |
| `s2_features.py` | step3 features on SegFormer regions and true outlines | CPU |
| `s3_presence.py` | CatBoost pothole present / absent; all images and DNIT-only | CPU |
| `s4_severity_transfer.py` | PothRGBD: all vs RGB-only severity features; SHREC: severity from true vs SegFormer outline | CPU |
| `s5_report.py` | tables, figures, `report.md` | CPU |
| `run_shrec_colab.ipynb` | runs everything on Colab | – |

All outputs go to Google Drive (`MyDrive/shrec2022/run/`). Every step skips itself when its output exists, so an
interrupted session continues where it stopped.

## Data

Prepared once with `00_shrec_dataset_prep.ipynb` → `MyDrive/shrec2022/shrec_prepared_640x480_v2.tar`
(images resized to 640×480; masks: 0 background, 1 crack, 2 pothole). Note: the released Pothole Mix masks use
**red = pothole, green = crack** (the SHREC paper text states other colours).
