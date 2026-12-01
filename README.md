# Image-Adaptive Frequency Selection for FreqNet

Code, notebooks and result data for our ICoDIT 2026 paper on detecting AI-generated images.

**In one sentence:** FreqNet throws away the same block of low frequencies for every image; we let each image choose which frequency bands to keep, and that small change makes the detector more accurate and more consistent.

---

## The idea

[FreqNet](https://github.com/chuangchuangtan/FreqNet-DeepfakeDetection) spots fake images by looking at their frequency spectrum, where generators leave tell-tale traces. Its first step is a fixed high-pass filter: it zeroes a square in the centre of the spectrum (the low frequencies) for every image, regardless of content.

**Dynamic FreqNet** replaces only that first step:

1. Split the spectrum outside a small cutoff (radius 0.20) into **8 rings** (frequency bands).
2. Measure the average log-magnitude of each ring, normalised within the image.
3. A tiny MLP (8 → 32 → 8, sigmoid) turns those 8 numbers into **8 weights between 0 and 1**, one per ring.
4. Multiply the spectrum by those weights and continue through the unchanged FreqNet backbone.

Everything after the first step is identical to the original FreqNet, and both models start from the same initial weights for a given seed, so any difference comes from the adaptive filter alone.

To check that the gain comes from the *adaptiveness* and not just from a different filter shape, we also train two controls that use the same rings:

| Variant | First-step filter |
|---|---|
| `original_freqnet` | Fixed square high-pass (the original) |
| `ring_ones_freqnet` | Same rings, every weight = 1 (plain radial high-pass) |
| `static_ring` | Same rings, one learned weight per ring shared by all images |
| `dynamic_freqnet` | Same rings, weights predicted **per image** (ours) |

Two non-frequency baselines are included for reference: a simple CNN and AlexNet trained from scratch.

---

## Key results

**Test set:** 11,068 images (5,534 real / 5,534 fake), 14 generators: 9 GANs (AttGAN, BEGAN, CramerGAN, InfoMaxGAN, MMDGAN, RelGAN, S3GAN, SNGAN, STGAN) and 5 diffusion models (DALL·E 3, Midjourney v6, SD 2.1, SD 3, SDXL).

**Across 3 seeds (42, 43, 44), mean ± SD**

| Model | ROC-AUC | Accuracy |
|---|---|---|
| Simple CNN | 0.956 ± 0.003 | 0.889 ± 0.007 |
| AlexNet (scratch) | 0.953 ± 0.003 | 0.877 ± 0.005 |
| Original FreqNet | 0.986 ± 0.003 | 0.940 ± 0.007 |
| Ring-ones FreqNet | 0.987 ± 0.003 | 0.946 ± 0.010 |
| **Dynamic FreqNet** | **0.995 ± 0.002** | **0.966 ± 0.005** |

- Dynamic beats Original FreqNet in **all 3 seeds** (+0.8 pts AUC, +2.6 pts accuracy, paired t-test p ≈ 0.03).
- Ring-ones is **not** reliably better than Original (p ≈ 0.67), so the rings alone don't explain the gain; the per-image weighting does.
- Dynamic wins on every one of the 14 generators.

**Robustness checks**

| Check | What it shows |
|---|---|
| JPEG compression (quality 90 → 15) | Both models drop, but Dynamic keeps a higher AUC at every quality level, so its advantage is not a low-frequency shortcut that compression destroys. |
| Cross-dataset (GenImage, never seen in training, no fine-tuning) | All models drop to ~0.70 AUC. Dynamic is still the best (0.726 vs 0.706 for Original; bootstrap 95% CI of the gap excludes zero). |
| Near-duplicate check (perceptual hash) | Re-scores the test set after removing images that look almost identical to training images, to rule out leakage. |

> **Caveat on the cross-dataset test:** in the GenImage subset, all real images are JPEG and all fakes are PNG. A detector could partly read the file format rather than the content. Treat those numbers as indicative, not definitive.

---

## Repository layout

| Path | What it does |
|---|---|
| `freqnet.ipynb` | Trains the original FreqNet baseline (`rgb_baseline`). |
| `dynamic_freqnet_training.ipynb` | Trains Dynamic FreqNet and the ring controls. Set `INPUT_MODE` to `dynamic`, `static_ring`, `ring_ones` or `rgb_baseline`. |
| `normal_cnn_and_alexnet.ipynb` | Trains the simple CNN or AlexNet baseline (`ARCHITECTURE` flag). |
| `model_comparison.ipynb` | Evaluates all trained checkpoints on the test set; thresholds tuned on the validation split. |
| `jpeg_comparison.ipynb` | JPEG-compression robustness test (Original vs Dynamic). |
| `cross_evaluation.ipynb` | Cross-dataset test on GenImage with fixed, source-tuned thresholds. |
| `GenerateImageSubsetGenImage.py` | Downloads and builds the GenImage external test subset from Hugging Face. |
| `duplicate_prompt_check.ipynb` | Near-duplicate / leakage check between train and test. |
| `dynamic_learned_bands_plotting.ipynb` | Plots the learned band weights (paper Fig. 4). |
| `modelcomparisondata/` | Main test-set metrics and per-generator results. |
| `multiseedcomparisondata/` | Per-seed metrics, mean ± SD summary and paired tests (`seed_stats.py`). |
| `jpegcompressiondata/` | JPEG robustness metrics and curves. |
| `crossevaluationdata/` | Cross-dataset metrics, composition and bootstrap AUC. |

Some notebook docstrings refer to the scripts by their original names (`DynamicFreqnet_matched.py` = `dynamic_freqnet_training.ipynb`, `prepare_genimage_subset.py` = `GenerateImageSubsetGenImage.py`, `cross_dataset_eval.py` = `cross_evaluation.ipynb`).

---

## How to reproduce

The notebooks were written for **Kaggle with a GPU** and use `/kaggle/working` and `/kaggle/input` paths. To run elsewhere, set `DATASET_ROOT` and change those paths.

**Requirements:** Python 3.10+, PyTorch, torchvision, numpy, pandas, scikit-learn, Pillow, tqdm, matplotlib, kagglehub. Extra: `imagehash` for the duplicate check; `huggingface_hub` and `pyarrow` for the GenImage subset.

1. **Data.** The training set is the Kaggle dataset [`nocturnalnerd/balanced-dataset-701020`](https://www.kaggle.com/datasets/nocturnalnerd/balanced-dataset-701020) (balanced 70/10/20 train/validation/test split). Notebooks download it automatically with `kagglehub`.
2. **FreqNet backbone.** Notebooks clone the [official FreqNet repo](https://github.com/chuangchuangtan/FreqNet-DeepfakeDetection) at runtime and import its `networks/freqnet.py`.
3. **Train.** Run `freqnet.ipynb`, `dynamic_freqnet_training.ipynb` (once per `INPUT_MODE`) and `normal_cnn_and_alexnet.ipynb` (once per architecture). Change `SEED` to 42, 43 and 44 for the multi-seed results.
4. **Evaluate.** Point `model_comparison.ipynb` at the saved checkpoints and run it. Then run `jpeg_comparison.ipynb`.
5. **Cross-dataset.** Run `python GenerateImageSubsetGenImage.py --out_dir genimage_subset --per_generator 500`, then `cross_evaluation.ipynb`.

**Training settings:** 256×256 input, batch size 16, Adam, learning rate 1e-4, up to 30 epochs with early stopping (patience 10). Dynamic FreqNet uses cutoff 0.20, 8 bands, MLP hidden size 32.

Please also cite the original FreqNet paper (Tan et al., AAAI 2024) and, if you use the cross-dataset subset, GenImage (Zhu et al., NeurIPS 2023).

## Acknowledgements

The backbone is from [FreqNet-DeepfakeDetection](https://github.com/chuangchuangtan/FreqNet-DeepfakeDetection). The external test set uses the community [Tiny-GenImage](https://huggingface.co/datasets/TheKernel01/Tiny-GenImage) upload of GenImage (CC BY-NC-SA 4.0).
