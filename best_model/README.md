# Best Model: `LightOnOCR-2-1B` + Weight-Space LoRA (`svd_rank6_soup`)

Our highest-performing math OCR model on `fermat_package` (`test15_gt.csv` held-out test set):
- **WER:** `0.1749`
- **CER:** `0.0871`
- **Normalized CER:** `0.0761`

---

## Folder Contents

```text
best_model/
├── lora_adapter/
│   ├── adapter_model.safetensors   # Weight-space-programmed LoRA weights (39 MB, Epoch 3+4 Soup + SVD Rank-6)
│   └── adapter_config.json         # PEFT LoRA config (r=16, lora_alpha=32, Qwen3 decoder)
├── run_inference.py                # Standalone CLI & Python module for loading + inference + post-correction
└── README.md                       # This guide
```

*(Base model `lightonai/LightOnOCR-2-1B` is ~1.9 GB and downloads automatically from Hugging Face on first run.)*

---

## 1. Setup on Any Laptop (Mac Apple Silicon / NVIDIA CUDA / CPU)

```bash
git clone https://github.com/ahmadsameh8/pix2text-mfr-finetune.git
cd pix2text-mfr-finetune/best_model

python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install "transformers>=5.0.0" peft accelerate torch safetensors pillow
```

*(On an NVIDIA GPU machine, install CUDA-enabled PyTorch from [pytorch.org](https://pytorch.org) first.)*

---

## 2. Run Inference from the Command Line

**Single image:**
```bash
python run_inference.py path/to/math_page.png
```

**Whole folder of images (saved to JSONL):**
```bash
python run_inference.py path/to/images_folder --output predictions.jsonl
```

---

## 3. Load and Use Inside Your Own Python Code

```python
import torch
from PIL import Image
from peft import PeftModel
from transformers import LightOnOcrForConditionalGeneration, LightOnOcrProcessor
from run_inference import post_correct_ocr

BASE_MODEL = "lightonai/LightOnOCR-2-1B"
ADAPTER_DIR = "./lora_adapter"

device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

# 1. Load base LightOnOCR-2-1B + merge our fine-tuned LoRA adapter
processor = LightOnOcrProcessor.from_pretrained(BASE_MODEL)
base = LightOnOcrForConditionalGeneration.from_pretrained(BASE_MODEL, dtype=dtype).to(device)
model = PeftModel.from_pretrained(base, ADAPTER_DIR).merge_and_unload().eval()
model.config.use_cache = True

# 2. Preprocess image (resize longest edge to 1024px)
img = Image.open("path/to/math_page.png").convert("RGB")
w, h = img.size
if max(w, h) > 1024:
    scale = 1024 / max(w, h)
    img = img.resize((int(round(w * scale)), int(round(h * scale))), Image.BICUBIC)

conv = [{"role": "user", "content": [{"type": "image", "image": img}]}]
inputs = processor.apply_chat_template(
    conv, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
)
inputs = {k: v.to(device=device, dtype=dtype) if v.is_floating_point() else v.to(device) for k, v in inputs.items()}

# 3. Generate & post-correct
with torch.inference_mode():
    output_ids = model.generate(**inputs, max_new_tokens=1024, do_sample=False, use_cache=True)

raw_text = processor.decode(output_ids[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
final_text = post_correct_ocr(raw_text)
print(final_text)
```
