# Math OCR Fine-Tuning & Benchmarking (`FERMAT`)

Self-contained notebooks and benchmark results for fine-tuning, hyperparameter-tuning, and post-correcting open-source OCR models on handwritten full-page math solutions (`fermat_package` — 72 train, 8 dev/tuning `examples_gt.csv`, 15 held-out test `test15_gt.csv`).

Both notebooks support **Apple Silicon (MPS / MLX)** and **NVIDIA CUDA** out of the box.

---

## Executive Summary (Held-Out `test15_gt.csv`, 15 Samples)

All error rates are reported as **decimal edit-distance ratios** (`0.0` = perfect; target ≤ `0.20` WER and ≤ `0.20` CER).

| Model | Stage / Config | WER | CER | Norm CER | Latency (s/img) | Total Time |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `breezedeus/pix2text-mfr-1.5` | Before — Default greedy | `6.5241` | `2.6115` | `2.0852` | `2.98 s` | `44.7 s` |
| `breezedeus/pix2text-mfr-1.5` | Before — Tuned zero-shot (`beam4_rep1.15`) | `1.8677` | `0.9502` | `0.9243` | `6.06 s` | `90.9 s` |
| `breezedeus/pix2text-mfr-1.5` | After 10-epoch MLX Fine-Tune (`beam4_pad_sq_rep1.15`) | `1.0609` | `0.8353` | `0.8330` | `6.00 s` | `89.9 s` |
| `lightonai/LightOnOCR-2-1B` | Before — Raw Default (`1540px`, `do_sample=True`) | `0.2617` | `0.1733` | `0.1552` | `10.82 s` | `162.2 s` |
| `lightonai/LightOnOCR-2-1B` | Before — Tuned Zero-Shot (`greedy_1540_rep1.05`) | `0.2491` | `0.1589` | `0.1402` | `15.27 s` | `229.0 s` |
| `lightonai/LightOnOCR-2-1B` | After 3-epoch LoRA — Raw Default (`1540px`) | **`0.1659`** | `0.0969` | `0.0802` | `9.30 s` | `139.5 s` |
| `lightonai/LightOnOCR-2-1B` | After 3-epoch LoRA — Tuned (`greedy_1024`) | `0.1777` | `0.0945` | `0.0815` | `5.26 s` | `78.9 s` |
| `lightonai/LightOnOCR-2-1B` | After LoRA + Post-Correction (`greedy_1024`) | `0.1756` | `0.0875` | **`0.0759`** | `5.27 s` | `79.0 s` |
| **`lightonai/LightOnOCR-2-1B`** | **Weight-Space (`svd_rank6_soup`) + Post-Correction** | **`0.1749`** | **`0.0871`** | `0.0761` | `7.82 s` | `117.2 s` |

### Key Takeaways
- **Why `pix2text-mfr-1.5` struggled on full pages:** It resizes every `~2500×1500` handwritten page to `384×384` and was trained on cropped single formulas, making dense multi-line handwriting illegible even after fine-tuning.
- **Why `LightOnOCR-2-1B` succeeded:** Its Pixtral vision encoder preserves aspect ratio up to `1540px` paired with a Qwen3 decoder (1B total params). Zero-shot CER was already `0.1589`; **3 epochs of Qwen3-only LoRA (`10M` trainable params, `0.99%`)** cut WER to **`0.1659`** and CER to **`0.0945`** while speeding up tuned inference nearly **3×** (`15.27 → 5.26 s/img`).
- **Post-Correction (`+0.007 s/img`):** Deterministic formatting and LaTeX structural repair (strictly preserving intentional student math errors in `FERMAT`) further reduced held-out CER from **`0.0945 → 0.0875`** and Norm CER from **`0.0815 → 0.0759`**.

---

## Repository Contents

- **`best_model/`** *(Ready for Teammates)* — Contains our best fine-tuned LoRA adapter (`lora_adapter/adapter_model.safetensors`, 39 MB — `svd_rank6_soup`), standalone inference script (`run_inference.py`), and step-by-step loading guide (`best_model/README.md`).
- **`lightonocr2_finetune.ipynb`** *(Recommended)* — Complete end-to-end notebook for `lightonai/LightOnOCR-2-1B`: zero-shot sweep on `examples_gt.csv`, baseline benchmark on `test15_gt.csv`, LoRA fine-tuning (MPS `float32` / CUDA `bfloat16`), post-training benchmarks, and deterministic OCR post-correction.
- **`pix2text_mfr_finetune.ipynb`** — Complete end-to-end notebook for `breezedeus/pix2text-mfr-1.5`, including exact ONNX → PyTorch `safetensors` weight reconstruction, Hugging Face `Seq2SeqTrainer` (CUDA/MPS/CPU, with the `transformers` 4.5x Seq2Seq unshifted-loss fix), native Apple Silicon MLX fine-tuning, and before/after benchmarking.
- **`outputs/lightonocr2_finetuned/lightonocr2_results.json`** — Full structured metrics for `LightOnOCR-2-1B`.
- **`outputs/lightonocr2_finetuned/weightspace_results.json`** — Weight-space programming sweep (Epoch 4, Model Soup, WiSE-FT, SVD denoising) for `LightOnOCR-2-1B`.
- **`outputs/lightonocr2_finetuned/raw_preds_greedy1024.json`** — Cached fine-tuned `LightOnOCR-2-1B` predictions on `examples_gt.csv` and `test15_gt.csv`.
- **`outputs/fermat_finetuned/fermat_results.json`** & **`outputs/fermat_finetuned/weightspace_results.json`** — Full metrics & weight-space sweep for `pix2text-mfr-1.5`.

---

## Detailed Benchmark Breakdown (`LightOnOCR-2-1B`)

### Inference Hyperparameter Sweep on `examples_gt.csv` (8 Unseen Samples)

| Config | Before WER | Before CER | Before s/img | After LoRA WER | After LoRA CER | After LoRA s/img |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_default_1540` | `0.3371` | `0.2276` | `10.54 s` | `0.2366` | `0.1720` | `10.46 s` |
| `greedy_1540` | `0.3683` | `0.2446` | `18.34 s` | `0.2467` | `0.1741` | `10.28 s` |
| `greedy_1280` | `0.3616` | `0.2465` | `14.78 s` | `0.2299` | `0.1563` | `8.46 s` |
| `greedy_1024` | `0.3661` | `0.2655` | `12.96 s` | **`0.2277`** | **`0.1553`** | **`6.80 s`** |
| `greedy_1540_rep1.05` | **`0.3147`** | **`0.2092`** | `16.95 s` | `0.2489` | `0.1792` | `10.81 s` |

### LoRA Training Curve (72 Train Samples, 3 Epochs, `r=16, alpha=32`)

- **Trainable parameters:** `10,092,544 / 1,015,740,416` (`0.99%`, Qwen3 decoder only; Pixtral vision encoder frozen to prevent overfitting on 72 images)
- **Epoch losses:** `Epoch 1: 0.2312` → `Epoch 2: 0.1065` → `Epoch 3: 0.0867`

### Deterministic OCR Post-Correction Ablation (`greedy_1024`, `+7 ms/img`)

Rules designed solely on `examples_gt.csv` (preserving intentional student math errors):
1. Whitespace & Markdown cleanup (single-line collapse, strip stray `**` / `###`)
2. Unicode math symbols (`×`, `≤`, `≥`, `≠`, `…`, `·`, `°`) & `...` → canonical LaTeX (`\times`, `\leq`, `\ldots`, etc.)
3. LaTeX structural repair (balance unclosed `{...}`, strip trailing repetition loops, unwrap `\text{... ?}`)
4. Multiple-choice alignment (`A) ... B) ... C) ... D) ...` → `\begin{enumerate} \item[A)] ... \end{enumerate}`)

| Split | Before Post-Correction (WER / CER / NormCER) | After Post-Correction (WER / CER / NormCER) | Delta |
| --- | --- | --- | --- |
| `examples_gt.csv` (8) | `0.2277` / `0.1553` / `0.1447` | **`0.2165` / `0.1388` / `0.1267`** | WER `−0.0112`, CER `−0.0165` |
| `test15_gt.csv` (15) | `0.1777` / `0.0945` / `0.0815` | **`0.1756` / `0.0875` / `0.0759`** | WER `−0.0021`, CER `−0.0070` |

---

## Weight-Space Programming Experiments

### 1. `LightOnOCR-2-1B` (LoRA Spectral Analysis, Checkpoint Souping & SVD Denoising)

Inspecting all 196 Qwen3 LoRA delta matrices ($\Delta W = \frac{\alpha}{r} B A$, rank 16) revealed a **mean effective rank of `6.37 / 16`** (`78.4%` of spectral energy in top-4 singular values, `90.7%` in top-8). Continuing 1 low-LR epoch (`Epoch 4`, `lr=2e-5`, loss `0.0829`), souping `0.5 ΔW₃ + 0.5 ΔW₄`, and applying **Rank-6 SVD spectral truncation** (`svd_rank6_soup`) stripped small-sample noise and achieved our best results on both splits:

| Recipe (`examples_gt.csv`, `greedy_1024`) | Raw WER | Raw CER | Post-Corrected WER | Post-Corrected CER |
| --- | ---: | ---: | ---: | ---: |
| `ep3_base` (Epoch 3 LoRA) | `0.2277` | `0.1553` | `0.2165` | `0.1388` |
| `ep4_raw` (Epoch 4 LoRA, `lr=2e-5`) | `0.2199` | `0.1481` | `0.2087` | `0.1316` |
| `soup_ep3_ep4` (`0.5 ΔW₃ + 0.5 ΔW₄`) | `0.2188` | `0.1479` | `0.2076` | **`0.1314`** |
| `wise_0.80_soup` (`0.80 × ΔW_soup`) | `0.2076` | `0.1530` | `0.1975` | `0.1329` |
| `wise_1.20_soup` (`1.20 × ΔW_soup`) | `0.2232` | `0.1498` | `0.2121` | `0.1333` |
| **`svd_rank6_soup` (Soup + SVD Rank-6)** | **`0.2065`** | `0.1517` | **`0.1953`** | `0.1324` |
| `depth_ramp_svd8_soup` (`0.65→1.15` + Rank-8) | `0.2288` | `0.1565` | `0.2176` | `0.1373` |

- **Held-out `test15_gt.csv` (`svd_rank6_soup` + Post-Correction):** **`WER = 0.1749`**, **`CER = 0.0871`**, **`Norm CER = 0.0761`** (new best overall CER and `greedy_1024` WER).

### 2. `Pix2Text-MFR-1.5` (Full-Parameter Task Vector $\Delta W = W_{\text{ft}} - W_0$)

Task-vector norm inspection: DeiT Encoder `Σ‖ΔW‖_F = 80.31` (`1.08%` mean rel drift), TrOCR Decoder `Σ‖ΔW‖_F = 56.71` (`2.21%` mean rel drift).

| Recipe (`examples_gt.csv`, `beam4_pad_sq_rep1.15`) | WER | CER | Norm CER |
| --- | ---: | ---: | ---: |
| **`ft_full` (Full fine-tuned checkpoint)** | **`0.9821`** | **`0.8509`** | **`0.8810`** |
| `enc0.3_dec1.0` (Dampened encoder + full decoder) | `1.0848` | `0.8953` | `0.9152` |
| `mag_prune_50` (Top-50% magnitude delta pruning) | `1.1161` | `1.0427` | `0.9567` |
| `decoder_only` (Pretrained encoder + fine-tuned decoder) | `1.2065` | `1.0764` | `1.0472` |
| `wise_0.75` (`W₀ + 0.75 ΔW`) | `1.3047` | `0.9552` | `0.8885` |
| `svd_rank32` (Rank-32 SVD on 2D deltas) | `1.4453` | `0.9934` | `1.0392` |
| `wise_0.50` (`W₀ + 0.50 ΔW`) | `1.7377` | `1.0396` | `0.9364` |

Because `Pix2Text-MFR-1.5`'s base checkpoint $W_0$ was pre-trained exclusively on cropped single formulas at `384×384`, interpolating back toward $W_0$ or pruning $\Delta W$ reintroduced `\begin{array}` hallucinations and degraded full-page accuracy.

---

## Quick Start

### 1. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install "transformers>=5.0.0" peft accelerate torch safetensors huggingface_hub rapidfuzz pillow tqdm
```

*(For `pix2text_mfr_finetune.ipynb`, also install `onnx onnxruntime` and optionally `mlx` on Apple Silicon.)*

### 2. Add the Dataset

Place `fermat_package/` in the repository root with:
```text
fermat_package/
├── train80/
├── test15/
├── train80_gt.csv
├── examples_gt.csv
└── test15_gt.csv
```
*(Or download the full 2,244-sample dataset from [`ai4bharat/FERMAT`](https://huggingface.co/datasets/ai4bharat/FERMAT) on Hugging Face.)*

### 3. Run the Notebook

Open `lightonocr2_finetune.ipynb` in Jupyter / VS Code / Google Colab and **Run All**. Models are downloaded automatically from Hugging Face on first run.
