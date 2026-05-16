"""Local prototype: Grounding DINO (text -> boxes) + SAM 2.1 (boxes -> pixel masks).

Usage:
    python test_grounded_sam.py [image_path] [comma,separated,queries]

Defaults: sample image, queries "person, chair, lamp".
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

from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

GDINO_REPO = "IDEA-Research/grounding-dino-tiny"
SAM_REPO = "facebook/sam2.1-hiera-base-plus"
SAM_CKPT = "sam2.1_hiera_base_plus.pt"
SAM_CFG = "configs/sam2.1/sam2.1_hiera_b+.yaml"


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
    queries_csv = sys.argv[2] if len(sys.argv) > 2 else "person, chair, lamp"
    queries = [q.strip().lower() for q in queries_csv.split(",") if q.strip()]
    print(f"[req] queries={queries}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    print(f"[env] torch={torch.__version__} device={device}")

    # --- Load Grounding DINO ---
    t0 = time.perf_counter()
    print(f"[load] Grounding DINO from {GDINO_REPO}")
    gdino_proc = AutoProcessor.from_pretrained(GDINO_REPO)
    gdino_model = AutoModelForZeroShotObjectDetection.from_pretrained(GDINO_REPO).to(device)
    gdino_model.eval()
    print(f"[load] Grounding DINO ready in {time.perf_counter() - t0:.1f}s")

    # --- Load SAM 2.1 ---
    t0 = time.perf_counter()
    print(f"[load] SAM 2.1 from {SAM_REPO}")
    sam_ckpt = hf_hub_download(SAM_REPO, SAM_CKPT)
    sam_model = build_sam2(SAM_CFG, sam_ckpt, device=device, apply_postprocessing=False)
    sam_predictor = SAM2ImagePredictor(sam_model)
    print(f"[load] SAM ready in {time.perf_counter() - t0:.1f}s")

    img = get_image(image_path)
    img_np = np.array(img)
    print(f"[run] image={img.size}")

    # --- Grounding DINO: text -> boxes ---
    # Format: text concepts joined by ". " ending with "."
    text_prompt = ". ".join(queries) + "."
    print(f"[gdino] prompt={text_prompt!r}")

    t0 = time.perf_counter()
    inputs = gdino_proc(images=img, text=text_prompt, return_tensors="pt").to(device)
    with torch.inference_mode():
        outputs = gdino_model(**inputs)
    results = gdino_proc.post_process_grounded_object_detection(
        outputs,
        threshold=0.30,
        text_threshold=0.25,
        target_sizes=[img.size[::-1]],  # (H, W)
    )[0]
    gdino_ms = (time.perf_counter() - t0) * 1000
    print(
        f"[gdino] done in {gdino_ms:.0f}ms, "
        f"detections={len(results['boxes'])}"
    )

    boxes = results["boxes"].cpu().numpy()  # (N, 4) xyxy
    labels = results["labels"]  # list[str]
    scores = results["scores"].cpu().numpy().tolist()

    for i, (b, l, s) in enumerate(zip(boxes.tolist(), labels, scores)):
        print(f"  {i}: label={l!r} score={s:.3f} box={[round(v, 1) for v in b]}")

    if len(boxes) == 0:
        print("[done] no boxes; nothing for SAM to segment.")
        return

    # --- SAM 2.1: boxes -> pixel masks ---
    t0 = time.perf_counter()
    with torch.inference_mode(), torch.autocast(device, dtype=dtype):
        sam_predictor.set_image(img_np)
        # batch: pass all boxes at once
        masks, mask_scores, _ = sam_predictor.predict(
            box=boxes,
            multimask_output=False,
        )
    sam_ms = (time.perf_counter() - t0) * 1000
    print(
        f"[sam] done in {sam_ms:.0f}ms, masks shape={masks.shape}, "
        f"per-box avg={sam_ms / max(1, len(boxes)):.0f}ms"
    )

    # masks: (N, 1, H, W) or (N, H, W) depending on multimask
    if masks.ndim == 4:
        masks = masks[:, 0]
    print(f"[sam] masks[0].sum()={int(masks[0].sum())}")

    total_ms = gdino_ms + sam_ms
    print(
        f"[done] total inference {total_ms:.0f}ms "
        f"({len(boxes)} masks from {len(queries)} queries)"
    )


if __name__ == "__main__":
    main()
