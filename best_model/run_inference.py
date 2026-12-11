"""Load our best fine-tuned LightOnOCR-2-1B (svd_rank6_soup LoRA) and run OCR inference.

Usage:
    # Single image:
    python run_inference.py path/to/image.png

    # Folder of images (prints or saves JSONL):
    python run_inference.py path/to/images_dir --output preds.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch
from PIL import Image
from peft import PeftModel
from transformers import LightOnOcrForConditionalGeneration, LightOnOcrProcessor

BASE_MODEL_ID = "lightonai/LightOnOCR-2-1B"
DEFAULT_ADAPTER_DIR = Path(__file__).resolve().parent / "lora_adapter"

UNICODE_TO_LATEX = {
    "×": r" \times ",
    "÷": r" \div ",
    "≤": r" \leq ",
    "≥": r" \geq ",
    "≠": r" \neq ",
    "…": r"\ldots",
    "·": r" \cdot ",
    "−": "-",
    "–": "-",
    "—": "-",
    "°": r"^\circ",
    "±": r" \pm ",
    "∞": r"\infty",
    "π": r"\pi",
    "θ": r"\theta",
    "α": r"\alpha",
    "β": r"\beta",
    "γ": r"\gamma",
    "Δ": r"\Delta",
    "→": r" \rightarrow ",
}


def post_correct_ocr(text: str) -> str:
    """Deterministic OCR/LaTeX cleanup that preserves student math errors."""
    s = text.replace("\r\n", "\n").replace("\r", "\n")
    s = re.sub(r"(?m)^#{1,6}\s+", "", s)
    s = re.sub(r"\*\*(.*?)\*\*", r"\1", s)
    s = re.sub(r"\s+", " ", s).strip()

    for sym, rep in UNICODE_TO_LATEX.items():
        s = s.replace(sym, rep)
    s = re.sub(r"\.\.\.", r"\\ldots", s)
    s = s.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac")
    s = re.sub(r"\\ge(?![a-zA-Z])", r"\\geq", s)
    s = re.sub(r"\\le(?![a-zA-Z])", r"\\leq", s)
    s = re.sub(r"\\to(?![a-zA-Z])", r"\\rightarrow", s)

    # Strip degenerate trailing loops and balance braces
    s = re.sub(r"(.{12,}?)(?:\s*\1){2,}$", r"\1", s)
    opens = s.count("{") - s.count(r"\{")
    closes = s.count("}") - s.count(r"\}")
    if opens > closes:
        s += "}" * (opens - closes)
    elif closes > opens:
        diff = closes - opens
        while diff > 0 and s.endswith("}"):
            s = s[:-1]
            diff -= 1

    s = re.sub(r"\\text\{\s*([a-zA-Z][^}]*\?)\s*\}", r"\1", s)

    if r"\begin{enumerate}" not in s and r"\begin{itemize}" not in s:
        m = re.search(
            r"\bA\)\s+(.*?)\s+B\)\s+(.*?)\s+C\)\s+(.*?)\s+D\)\s+(.*?)(?=\s+Answer:|\s*$)", s
        )
        if m:
            a, b, c, d = [g.strip() for g in m.groups()]
            enum_block = (
                f"\\begin{{enumerate}} \\item[A)] {a} \\item[B)] {b} "
                f"\\item[C)] {c} \\item[D)] {d} \\end{{enumerate}}"
            )
            s = s[: m.start()] + enum_block + s[m.end() :]

    return re.sub(r"\s+", " ", s).strip()


def load_best_model(
    base_model: str = BASE_MODEL_ID,
    adapter_dir: str | Path = DEFAULT_ADAPTER_DIR,
):
    """Load LightOnOCR-2-1B and merge our weight-space-programmed LoRA adapter."""
    if torch.cuda.is_available():
        device, dtype = torch.device("cuda"), torch.bfloat16
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device, dtype = torch.device("mps"), torch.float32
    else:
        device, dtype = torch.device("cpu"), torch.float32

    processor = LightOnOcrProcessor.from_pretrained(base_model)
    base = LightOnOcrForConditionalGeneration.from_pretrained(base_model, dtype=dtype).to(device)
    model = PeftModel.from_pretrained(base, str(adapter_dir)).merge_and_unload().eval()
    model.config.use_cache = True
    return model, processor, device, dtype


def run_ocr_on_image(
    image_path: str | Path,
    model,
    processor,
    device: torch.device,
    dtype: torch.dtype,
    *,
    longest_edge: int = 1024,
    max_new_tokens: int = 1024,
    apply_post_correction: bool = True,
) -> str:
    """Run OCR on a single image path and return transcribed text + LaTeX."""
    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    if max(w, h) > longest_edge:
        scale = longest_edge / float(max(w, h))
        img = img.resize(
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            Image.BICUBIC,
        )

    conv = [{"role": "user", "content": [{"type": "image", "image": img}]}]
    inputs = processor.apply_chat_template(
        conv,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    inputs = {
        k: v.to(device=device, dtype=dtype) if v.is_floating_point() else v.to(device)
        for k, v in inputs.items()
    }

    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
        )

    generated = output_ids[0, inputs["input_ids"].shape[1] :]
    raw_text = processor.decode(generated, skip_special_tokens=True).strip()
    return post_correct_ocr(raw_text) if apply_post_correction else raw_text


def main() -> None:
    parser = argparse.ArgumentParser(description="Run best LightOnOCR-2-1B + LoRA model on images.")
    parser.add_argument("input_path", help="Path to an image file or a directory of images")
    parser.add_argument("--base-model", default=BASE_MODEL_ID, help="Hugging Face model ID or local path")
    parser.add_argument("--adapter-dir", default=str(DEFAULT_ADAPTER_DIR), help="Path to lora_adapter/")
    parser.add_argument("--longest-edge", type=int, default=1024, help="Resize longest image edge (default: 1024)")
    parser.add_argument("--no-post-correct", action="store_true", help="Disable deterministic post-correction")
    parser.add_argument("--output", default=None, help="Optional JSONL output file for batch inference")
    args = parser.parse_args()

    model, processor, device, dtype = load_best_model(args.base_model, args.adapter_dir)
    target = Path(args.input_path)

    if target.is_dir():
        exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
        images = sorted(p for p in target.iterdir() if p.suffix.lower() in exts)
    else:
        images = [target]

    results = []
    for img_path in images:
        text = run_ocr_on_image(
            img_path,
            model,
            processor,
            device,
            dtype,
            longest_edge=args.longest_edge,
            apply_post_correction=not args.no_post_correct,
        )
        results.append({"file": img_path.name, "prediction": text})
        if not args.output:
            print(f"=== {img_path.name} ===\n{text}\n")

    if args.output:
        out = Path(args.output)
        out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in results) + "\n", encoding="utf-8")
        print(f"Saved {len(results)} predictions -> {out}")


if __name__ == "__main__":
    main()
