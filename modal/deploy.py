import time
import base64
import io

import modal

APP_NAME = "grounded-sam"
GPU_TYPE = "L4"
HF_CACHE_DIR = "/root/.cache/huggingface"
GDINO_REPO = "IDEA-Research/grounding-dino-tiny"
SAM_REPO = "facebook/sam2.1-hiera-base-plus"
SAM_CKPT = "sam2.1_hiera_base_plus.pt"
SAM_CFG = "configs/sam2.1/sam2.1_hiera_b+.yaml"
MAX_CONCURRENT_CONTAINERS = 3

volume = modal.Volume.from_name(f"{APP_NAME}-cache", create_if_missing=True)


def _register_pil_plugins():
    try:
        import pillow_avif  # noqa: F401
    except ImportError:
        pass
    try:
        from pillow_heif import register_heif_opener
        register_heif_opener()
    except ImportError:
        pass


image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install(
        "torch==2.12.0",
        "torchvision==0.27.0",
        "numpy<2",
        "pillow==11.0.0",
        "pillow-avif-plugin>=1.4.0",
        "pillow-heif>=0.18.0",
        "huggingface_hub==0.26.2",
        "hf_transfer==0.1.8",
        "pycocotools==2.0.8",
        "iopath",
        "hydra-core",
        "transformers>=4.50,<5",
        "accelerate>=0.26.0",
        "git+https://github.com/facebookresearch/sam2.git",
    )
    .env(
        {
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "HF_HOME": HF_CACHE_DIR,
        }
    )
)

app = modal.App(APP_NAME, image=image)


@app.cls(
    gpu=GPU_TYPE,
    volumes={HF_CACHE_DIR: volume},
    max_containers=MAX_CONCURRENT_CONTAINERS,
    memory=6144,
    cpu=2.0,
    scaledown_window=600,
    timeout=300,
)
@modal.concurrent(max_inputs=4)
class GroundedSAM:
    @modal.enter()
    def load(self):
        import torch
        from huggingface_hub import hf_hub_download
        from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        self.torch = torch
        device = "cuda"

        t0 = time.perf_counter()
        print(f"[load] Grounding DINO {GDINO_REPO}", flush=True)
        self.gdino_proc = AutoProcessor.from_pretrained(GDINO_REPO)
        self.gdino = AutoModelForZeroShotObjectDetection.from_pretrained(GDINO_REPO).to(device)
        self.gdino.eval()
        print(
            f"[load] Grounding DINO ready in {time.perf_counter() - t0:.1f}s",
            flush=True,
        )

        t0 = time.perf_counter()
        print(f"[load] SAM 2.1 {SAM_REPO}", flush=True)
        ckpt = hf_hub_download(SAM_REPO, SAM_CKPT)
        volume.commit()
        sam_model = build_sam2(SAM_CFG, ckpt, device=device, apply_postprocessing=False)
        self.sam = SAM2ImagePredictor(sam_model)
        print(f"[load] SAM ready in {time.perf_counter() - t0:.1f}s", flush=True)

    @modal.method()
    def predict(
        self,
        image_b64: str,
        queries: list[str],
        box_threshold: float = 0.30,
        text_threshold: float = 0.25,
    ) -> dict:
        import numpy as np
        from PIL import Image as PILImage
        from pycocotools import mask as mask_utils

        _register_pil_plugins()

        t_total = time.perf_counter()
        img_bytes = base64.b64decode(image_b64)
        img = PILImage.open(io.BytesIO(img_bytes)).convert("RGB")
        W, H = img.size
        img_np = np.array(img)
        queries = [q.strip().lower() for q in queries if q and q.strip()]
        if not queries:
            return {
                "image_width": W,
                "image_height": H,
                "masks": [],
                "queries": [],
                "detect_ms": 0,
                "segment_ms": 0,
                "inference_time_ms": 0,
            }
        print(f"[predict] img={W}x{H} queries={queries}", flush=True)

        text_prompt = ". ".join(queries) + "."

        t0 = time.perf_counter()
        inputs = self.gdino_proc(images=img, text=text_prompt, return_tensors="pt").to("cuda")
        with self.torch.inference_mode():
            outputs = self.gdino(**inputs)
        results = self.gdino_proc.post_process_grounded_object_detection(
            outputs,
            threshold=box_threshold,
            text_threshold=text_threshold,
            target_sizes=[(H, W)],
        )[0]
        detect_ms = (time.perf_counter() - t0) * 1000

        boxes = results["boxes"].cpu().numpy()
        labels = results.get("text_labels") or results.get("labels", [])
        scores = results["scores"].cpu().numpy().tolist()
        print(f"[predict] gdino done in {detect_ms:.0f}ms, boxes={len(boxes)}", flush=True)

        if len(boxes) == 0:
            return {
                "image_width": W,
                "image_height": H,
                "masks": [],
                "queries": queries,
                "detect_ms": round(detect_ms, 1),
                "segment_ms": 0,
                "inference_time_ms": round(detect_ms, 1),
            }

        t0 = time.perf_counter()
        with self.torch.inference_mode(), self.torch.autocast("cuda", dtype=self.torch.bfloat16):
            self.sam.set_image(img_np)
            masks, mask_scores, _ = self.sam.predict(box=boxes, multimask_output=False)
        segment_ms = (time.perf_counter() - t0) * 1000
        if masks.ndim == 4:
            masks = masks[:, 0]
        print(f"[predict] sam done in {segment_ms:.0f}ms, masks={masks.shape}", flush=True)

        out = []
        for i, (b, label, score, m) in enumerate(zip(boxes.tolist(), labels, scores, masks)):
            seg = (m > 0).astype(np.uint8)
            seg_fortran = np.asfortranarray(seg)
            rle = mask_utils.encode(seg_fortran)
            x1, y1, x2, y2 = b
            out.append(
                {
                    "id": i,
                    "label": str(label),
                    "bbox": [float(x1), float(y1), float(x2), float(y2)],
                    "score": float(score),
                    "area": int(seg.sum()),
                    "rle": {
                        "size": rle["size"],
                        "counts": rle["counts"].decode("utf-8"),
                    },
                }
            )

        total_ms = (time.perf_counter() - t_total) * 1000
        print(f"[predict] total {total_ms:.0f}ms, returning {len(out)} masks", flush=True)
        return {
            "image_width": W,
            "image_height": H,
            "masks": out,
            "queries": queries,
            "detect_ms": round(detect_ms, 1),
            "segment_ms": round(segment_ms, 1),
            "inference_time_ms": round(detect_ms + segment_ms, 1),
        }

    @modal.method()
    def segment_point(
        self,
        image_b64: str,
        x: float,
        y: float,
    ) -> dict:
        import numpy as np
        from PIL import Image as PILImage
        from pycocotools import mask as mask_utils

        _register_pil_plugins()

        t0 = time.perf_counter()
        img_bytes = base64.b64decode(image_b64)
        img = PILImage.open(io.BytesIO(img_bytes)).convert("RGB")
        W, H = img.size
        img_np = np.array(img)
        print(f"[point] img={W}x{H} point=({x:.1f}, {y:.1f})", flush=True)

        point_coords = np.array([[x, y]], dtype=np.float32)
        point_labels = np.array([1], dtype=np.int32)

        with self.torch.inference_mode(), self.torch.autocast("cuda", dtype=self.torch.bfloat16):
            self.sam.set_image(img_np)
            masks, scores, _ = self.sam.predict(
                point_coords=point_coords,
                point_labels=point_labels,
                multimask_output=True,
            )

        if masks.ndim == 4:
            masks = masks[:, 0]
        best = int(np.argmax(scores))
        chosen = (masks[best] > 0).astype(np.uint8)
        seg_fortran = np.asfortranarray(chosen)
        rle = mask_utils.encode(seg_fortran)
        ys, xs = np.where(chosen > 0)
        if xs.size > 0:
            bbox = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]
        else:
            bbox = [x, y, x, y]

        ms = (time.perf_counter() - t0) * 1000
        print(
            f"[point] done in {ms:.0f}ms, score={float(scores[best]):.3f} "
            f"area={int(chosen.sum())}",
            flush=True,
        )
        return {
            "image_width": W,
            "image_height": H,
            "mask": {
                "bbox": bbox,
                "score": float(scores[best]),
                "area": int(chosen.sum()),
                "rle": {
                    "size": rle["size"],
                    "counts": rle["counts"].decode("utf-8"),
                },
            },
            "inference_time_ms": round(ms, 1),
        }

    @modal.method()
    def warmup(self) -> str:
        return "ok"
