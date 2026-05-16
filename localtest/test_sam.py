"""Local prototype of SAM 2.1 base+ automatic mask generator.

Usage:
    python test_sam.py [image_path]
"""

import sys
import time
import io
import urllib.request
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from huggingface_hub import hf_hub_download

from sam2.build_sam import build_sam2
from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator

HF_REPO = "facebook/sam2.1-hiera-base-plus"
CHECKPOINT_FILENAME = "sam2.1_hiera_base_plus.pt"
MODEL_CFG = "configs/sam2.1/sam2.1_hiera_b+.yaml"


def get_image(path: str | None) -> Image.Image:
    if path and Path(path).exists():
        print(f"[img] loading {path}")
        return Image.open(path).convert("RGB")
    url = (
        "https://huggingface.co/datasets/huggingface/documentation-images/"
        "resolve/main/coco_sample.png"
    )
    print(f"[img] fetching sample from {url}")
    with urllib.request.urlopen(url) as r:
        return Image.open(io.BytesIO(r.read())).convert("RGB")


def main():
    image_path = sys.argv[1] if len(sys.argv) > 1 else None

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    print(f"[env] torch={torch.__version__} device={device} dtype={dtype}")

    t0 = time.perf_counter()
    print(f"[load] downloading {HF_REPO}/{CHECKPOINT_FILENAME}")
    ckpt = hf_hub_download(HF_REPO, CHECKPOINT_FILENAME)
    print(f"[load] checkpoint at {ckpt}")
    sam2 = build_sam2(MODEL_CFG, ckpt, device=device, apply_postprocessing=False)
    mask_generator = SAM2AutomaticMaskGenerator(
        sam2,
        points_per_side=32,
        pred_iou_thresh=0.7,
        stability_score_thresh=0.85,
        crop_n_layers=0,
        min_mask_region_area=300,
    )
    print(f"[load] done in {time.perf_counter() - t0:.1f}s")

    img = get_image(image_path)
    img_np = np.array(img)
    print(f"[run] image={img.size}")

    t0 = time.perf_counter()
    with torch.inference_mode(), torch.autocast(device_type=device, dtype=dtype):
        masks = mask_generator.generate(img_np)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    print(f"[run] generate done in {elapsed_ms:.0f}ms, masks={len(masks)}")
    for i, m in enumerate(sorted(masks, key=lambda m: -m["area"])[:5]):
        print(
            f"  {i}: area={m['area']} bbox={m['bbox']} "
            f"score={m.get('predicted_iou', 0):.3f}"
        )


if __name__ == "__main__":
    main()
