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
| **`lightonai/LightOnOCR-2-1B`** | **After LoRA + Post-Correction (`greedy_1024`)** | **`0.1756`** | **`0.0875`** | **`0.0759`** | **`5.27 s`** | **`79.0 s`** |

### Key Takeaways
- **Why `pix2text-mfr-1.5` struggled on full pages:** It resizes every `~2500×1500` handwritten page to `384×384` and was trained on cropped single formulas, making dense multi-line handwriting illegible even after fine-tuning.
- **Why `LightOnOCR-2-1B` succeeded:** Its Pixtral vision encoder preserves aspect ratio up to `1540px` paired with a Qwen3 decoder (1B total params). Zero-shot CER was already `0.1589`; **3 epochs of Qwen3-only LoRA (`10M` trainable params, `0.99%`)** cut WER to **`0.1659`** and CER to **`0.0945`** while speeding up tuned inference nearly **3×** (`15.27 → 5.26 s/img`).
- **Post-Correction (`+0.007 s/img`):** Deterministic formatting and LaTeX structural repair (strictly preserving intentional student math errors in `FERMAT`) further reduced held-out CER from **`0.0945 → 0.0875`** and Norm CER from **`0.0815 → 0.0759`**.

---

## Repository Contents

- **`lightonocr2_finetune.ipynb`** *(Recommended)* — Complete end-to-end notebook for `lightonai/LightOnOCR-2-1B`: zero-shot sweep on `examples_gt.csv`, baseline benchmark on `test15_gt.csv`, LoRA fine-tuning (MPS `float32` / CUDA `bfloat16`), post-training benchmarks, and deterministic OCR post-correction.
- **`pix2text_mfr_finetune.ipynb`** — Complete end-to-end notebook for `breezedeus/pix2text-mfr-1.5`, including exact ONNX → PyTorch `safetensors` weight reconstruction, Hugging Face `Seq2SeqTrainer` (CUDA/MPS/CPU, with the `transformers` 4.5x Seq2Seq unshifted-loss fix), native Apple Silicon MLX fine-tuning, and before/after benchmarking.
- **`outputs/lightonocr2_finetuned/lightonocr2_results.json`** — Full structured metrics for `LightOnOCR-2-1B`.
- **`outputs/lightonocr2_finetuned/raw_preds_greedy1024.json`** — Cached fine-tuned `LightOnOCR-2-1B` predictions on `examples_gt.csv` and `test15_gt.csv`.
- **`outputs/fermat_finetuned/fermat_results.json`** — Full structured metrics for `pix2text-mfr-1.5`.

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
