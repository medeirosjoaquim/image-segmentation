"""Local end-to-end test of Falcon-Perception with no Modal.

Usage:
    python test_model.py [image_path] [query]

Defaults: downloads a sample image, queries "person".
"""

import sys
import time
import io
import urllib.request
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForCausalLM

MODEL_ID = "tiiuae/Falcon-Perception"
DEFAULT_QUERY = "person"


def get_image(path_or_url: str | None) -> Image.Image:
    if path_or_url and Path(path_or_url).exists():
        print(f"[img] loading {path_or_url}")
        return Image.open(path_or_url).convert("RGB")

    url = path_or_url or (
        "https://huggingface.co/datasets/huggingface/documentation-images/"
        "resolve/main/coco_sample.png"
    )
    print(f"[img] fetching {url}")
    with urllib.request.urlopen(url) as r:
        return Image.open(io.BytesIO(r.read())).convert("RGB")


def main():
    image_path = sys.argv[1] if len(sys.argv) > 1 else None
    query = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_QUERY

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    print(f"[env] torch={torch.__version__} device={device} dtype={dtype}")

    t0 = time.perf_counter()
    print(f"[load] from_pretrained({MODEL_ID})")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        trust_remote_code=True,
        torch_dtype=dtype,
        device_map={"": device},
    )
    model.eval()
    print(f"[load] done in {time.perf_counter() - t0:.1f}s")

    print("[tok] loading PreTrainedTokenizerFast (bypass broken tokenizer_class)")
    from transformers import PreTrainedTokenizerFast
    tok = PreTrainedTokenizerFast.from_pretrained(MODEL_ID)
    for name, token in tok.special_tokens_map.items():
        if isinstance(token, str):
            setattr(tok, name, token)
            setattr(tok, name + "_id", tok.convert_tokens_to_ids(token))
    model._tokenizer = tok
    print(f"[tok] ready, vocab={len(tok)}")

    img = get_image(image_path)
    print(f"[run] image={img.size} query={query!r}")

    t0 = time.perf_counter()
    with torch.inference_mode():
        preds = model.generate(img, query)[0]
    print(f"[run] generate done in {(time.perf_counter() - t0) * 1000:.0f}ms")
    print(f"[run] preds={len(preds)}")
    for i, p in enumerate(preds[:5]):
        print(f"  {i}: xy={p['xy']} hw={p['hw']} rle_size={p['mask_rle']['size']}")


if __name__ == "__main__":
    main()
