# P4 — External Dataset Discovery & Evaluation Report

## 1. Executive Summary

- **Frozen model evaluated**: `aegisvision_resnet18_feature_v1` ([models/aegisvision_resnet18_feature_baseline.joblib](file:///c:/Users/CHAITANYA/Documents/AegisVision/models/aegisvision_resnet18_feature_baseline.joblib)), threshold `0.415` (`0.4149999999999999`), exact production preprocessing (`ResNet18_Weights.DEFAULT.transforms()`).
- **External data on disk**: Only **1,079 valid real images** (`genimage` `ADM/val/nature`, ImageNet `ILSVRC2012_val_*` JPEGs) are usable out of 331,453 entries (`330,374` zero-byte placeholder files; **`0` valid AI-generated images**). `community_forensics` and `wildfake` directories are empty (`0` files).
- **Evaluation verdict**: Because `fake_count == 0`, a complete two-class external generalization benchmark (ROC-AUC, fake recall, F1, balanced accuracy) **cannot be computed** and remains blocked until a complete two-class external dataset is acquired.
- **Key empirical finding on real-class specificity**: On these 1,079 unseen real ImageNet photos, the frozen production model correctly classified only **516 / 1,079 (`47.82%` specificity)** and misclassified **563 / 1,079 (`52.18%` false positive rate)** as AI-generated, with mean predicted-class confidence `76.53%`. Under image degradation (smaller files, lower resolution, blur, resizing), the false-positive rate degraded further to **`67.84%–72.75%`**.

---

## 2. Dataset Discovery & Inventory on Disk

| Location / Manifest | Valid Real (`0`) | Valid Fake (`1`) | Zero-Byte / Invalid | Usable as Independent Two-Class Eval? |
|---|---:|---:|---:|---|
| `data/external/genimage/ADM/.../val/nature` ([phase3_external_dataset_manifest.csv](file:///c:/Users/CHAITANYA/Documents/AegisVision/data/manifests/phase3_external_dataset_manifest.csv)) | `1,079` | `0` | `330,374` zero-byte (`train/ai`, `train/nature`, `val/ai`, partial `val/nature`) | **No (single-class real only)** — usable only for specificity / FPR & real-image robustness audit |
| `data/external/community_forensics` | `0` | `0` | `0` | **No (empty)** |
| `data/external/wildfake` | `0` | `0` | `0` | **No (empty)** |
| `data/raw/{real,ai}/tiny_genimage` (`AegisVision_Original`) | `500` | `500` | `0` | **No** — legacy development dataset with known severe square/aspect-ratio metadata shortcut |
| `data/raw/tigas/downloaded` (`TIGAS`) | `2,500` | `2,500` | `0` | **No** — training/validation/test source dataset |

---

## 3. Independence Verification (`1,079` External Real vs. `5,999` Project Images)

Evaluated by [src/models/evaluate_external_dataset.py](file:///c:/Users/CHAITANYA/Documents/AegisVision/src/models/evaluate_external_dataset.py) and recorded in [reports/p4_external_evaluation_metrics.json](file:///c:/Users/CHAITANYA/Documents/AegisVision/reports/p4_external_evaluation_metrics.json):

- **Internal external duplicates**: `0` duplicate SHA-256 hashes among the `1,079` images.
- **Exact SHA-256 overlap**: `0` matches against [aegisvision_unified_manifest.csv](file:///c:/Users/CHAITANYA/Documents/AegisVision/data/manifests/aegisvision_unified_manifest.csv) (`5,999` raw images) and `0` matches against [aegisvision_group_experiment_preprocessed_manifest.csv](file:///c:/Users/CHAITANYA/Documents/AegisVision/data/manifests/aegisvision_group_experiment_preprocessed_manifest.csv) (`4,999` preprocessed TIGAS images).
- **Source filename/ID overlap**: `0` overlapping `ILSVRC2012_val_*` IDs between the external subset (`41085..49989`, `n=1,079`) and TIGAS (`50..49944`, `n=1,286` ILSVRC images).
- **Perceptual hash (`pHash` DCT 64-bit) near-duplicate audit** across all `5,999` project images (including renamed `Tiny-GenImage` files):
  - Pairs with Hamming distance `<= 6`: **`0`**
  - Pairs with Hamming distance `<= 10`: **`1`** (`phash_min_distance_across_all = 10`)
- **Source/generator independence limitation**: Even though zero exact or tight near-duplicate images overlap, `TIGAS` already contains `1,286` `ILSVRC2012_val_*` real ImageNet photos and GenImage-derived generator subsets (`ADM`, `BigGAN`, `Glide`, `Midjourney`, `sd14`, `sd15_1`, `sd15_2`, `VQDM`, `wuk`), and `Tiny-GenImage` also uses ImageNet/COCO real photos. Therefore, `GenImage` is **not domain-independent** of ImageNet real-photo provenance.

---

## 4. Frozen Production Model Evaluation (`n = 1,079` Real Images)

Positive class definition: `1 = AI-generated` when `fake_probability >= 0.415`.

### Overall Results
| Metric | Value | Notes |
|---|---:|---|
| Sample count (`real` / `fake`) | `1,079` (`1,079` / `0`) | Single-class real-only sample |
| True Negatives (`Real` predicted `Real`) | `516` | — |
| False Positives (`Real` flagged `AI-generated`) | `563` | — |
| Specificity (Real recall) / Accuracy | **`47.82%`** (`0.4782`) | Compare internal TIGAS test specificity `277/557 = 49.73%` |
| False Positive Rate (`FPR`) | **`52.18%`** (`0.5218`) | At `0.5` threshold: `43.47%` fake rate |
| Mean / Median `fake_probability` | `0.4650` / `0.4362` | `std=0.3081`, `p10=0.0656`, `p90=0.9191` |
| Mean / Median predicted-class confidence | `76.53%` / `78.66%` | Model is frequently overconfident on misclassified real photos |
| `ROC-AUC`, `Precision`, `Recall`, `F1`, `Balanced Accuracy`, `FNR` | **`null` (undefined)** | Cannot be calculated with `0` valid AI-generated (`label=1`) images |

### Subgroup Breakdown (`n = 1,079`)
- **By File Size Quartile** (strongest shift observed):
  - `Q1_smallest` (`n=270`): FPR **`62.22%`** (specificity `37.78%`, mean `fake_prob=0.5374`)
  - `Q2` (`n=270`): FPR **`57.04%`** (specificity `42.96%`, mean `fake_prob=0.4973`)
  - `Q3` (`n=269`): FPR **`50.19%`** (specificity `49.81%`, mean `fake_prob=0.4483`)
  - `Q4_largest` (`n=270`): FPR **`39.26%`** (specificity `60.74%`, mean `fake_prob=0.3769`)
- **By Resolution**: `small_lt_400px` (`n=36`) FPR **`69.44%`**, `medium_400_to_600px` (`n=989`) FPR **`51.16%`**, `large_gt_600px` (`n=54`) FPR **`59.26%`**.
- **By Aspect Ratio**: `landscape` (`n=755`) FPR **`51.39%`**, `portrait` (`n=283`) FPR **`53.00%`**, `square` (`n=41`) FPR **`60.98%`**.
- **By Original Color Mode**: `L` grayscale (`n=31`) FPR **`64.52%`**, `RGB` (`n=1,048`) FPR **`51.81%`**.

### Controlled Robustness on In-Memory Copies (`n = 1,079`, Originals Untouched)
| Transformation | Specificity (Real Correct) | False Positive Rate | Mean `fake_probability` |
|---|---:|---:|---:|
| `original` | `47.82%` (`516/1079`) | `52.18%` | `0.4650` |
| `png_conversion` | `47.82%` (`516/1079`) | `52.18%` | `0.4650` |
| `center_crop_90` | `41.89%` (`452/1079`) | `58.11%` | `0.5154` |
| `jpeg_q75` | `41.52%` (`448/1079`) | `58.48%` | `0.5106` |
| `resize_0_75` | `32.16%` (`347/1079`) | `67.84%` | `0.5757` |
| `mild_blur` | `29.75%` (`321/1079`) | `70.25%` | `0.5911` |
| `resolution_128` | `27.25%` (`294/1079`) | `72.75%` | `0.6033` |

**Interpretation**: Downsampling, blur, and smaller compressed JPEG files systematically push `fake_probability` upward, raising real-image false positives from `52.18%` to `72.75%`. This shows clear sensitivity to image quality/compression shifts in addition to modest TIGAS discrimination.

---

## 5. Candidate External Datasets for Two-Class Evaluation (Not Downloaded)

No large dataset was downloaded during this audit. Candidate datasets for future user-approved two-class evaluation:

| Dataset | Source | License | Approximate Scale | Real Sources & Generators | Independence vs. TIGAS |
|---|---|---|---|---|---|
| **`OwensLab/CommunityForensics-Eval` (`CompEval`)** | Hugging Face (`OwensLab/CommunityForensics-Eval`) | `CC BY-NC-SA 4.0` (non-commercial research) | ~51,836 images (multi-GB Parquet) | Real: RAISE, COCO, FFHQ, LAION; Fake: 21 latent/pixel diffusion, GAN, and commercial generators | **High** — includes non-ImageNet real sources (RAISE/FFHQ/LAION) and diverse unseen generators |
| **SynthBuster** | Zenodo | `CC BY-NC-SA 4.0` | 9,000 synthetic images (1,000 × 9 models; pair with non-ImageNet real photos like RAISE/COCO) | DALL-E 2/3, Firefly, Midjourney v5, SDXL/SD1.x/SD2, GLIDE | **Moderate-High** for modern generators (requires independent real baseline like RAISE-1k) |
| **Chameleon** | Author release / paper benchmark | Academic research only (restricted; request via authors) | ~26,000 test images | Curated human-challenging real & synthetic web images | **High**, but restricted access |
| **GenImage (complete `ADM` or non-overlapping subsets)** | GitHub (`GenImage-Dataset/GenImage`) | `CC BY-NC-SA 4.0` | ~12,000 images per generator `val` split (~1–3 GB per generator; full benchmark >100 GB) | ImageNet `val` real + ADM, BigGAN, GLIDE, Midjourney, SD1.4, SD1.5, VQDM, Wukong | **Low-Moderate** — TIGAS already uses GenImage generators and ImageNet real sources (only useful as a same-domain check, not true out-of-distribution proof) |

**Recommended next acquisition (requires explicit user approval before downloading)**: Download a bounded, hash-checked evaluation subset of **`OwensLab/CommunityForensics-Eval`** (`CompEval` split) into `data/external/community_forensics/` (requires verifying Hugging Face download size and ensuring sufficient free disk space before pulling multi-GB Parquet shards).
