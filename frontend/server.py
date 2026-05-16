import os
import base64
import io
import logging
import time
from pathlib import Path

from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

import httpx
import numpy as np
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pycocotools import mask as mask_utils
from PIL import Image

try:
    import pillow_avif  # noqa: F401
except ImportError:
    pass
try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger("segment")

MODAL_URL = os.environ.get("MODAL_URL", "")
MODAL_PROXY_KEY = os.environ.get("MODAL_PROXY_KEY", "")
MODAL_PROXY_SECRET = os.environ.get("MODAL_PROXY_SECRET", "")
FALCON_API_KEY = os.environ.get("FALCON_API_KEY", "")

PALETTE = [
    "#ff3b30", "#34c759", "#0a84ff", "#ffd60a", "#ff2d92",
    "#5ac8fa", "#ff9500", "#bf5af2", "#30d158", "#ff453a",
    "#64d2ff", "#ac8fff", "#5e5ce6", "#ff9f0a",
    "#32d74b", "#ff6482", "#a2845e", "#7d7aff", "#ffdf6a",
    "#3aa6ff", "#ff6b3a", "#76e0a8", "#ffb84d", "#c47bff",
]

app = FastAPI(title="Grounded SAM Frontend")
STATIC_DIR = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
async def index():
    return (STATIC_DIR / "index.html").read_text()


def _err(status: int, msg: str):
    return JSONResponse({"ok": False, "error": msg}, status_code=status)


@app.post("/segment_point")
async def segment_point(
    image: UploadFile = File(...),
    x: float = Form(...),
    y: float = Form(...),
):
    if not all([MODAL_URL, MODAL_PROXY_KEY, MODAL_PROXY_SECRET, FALCON_API_KEY]):
        return _err(500, "Server not configured.")
    img_bytes = await image.read()
    log.info(f"point: size={len(img_bytes)}B point=({x:.1f},{y:.1f})")
    if len(img_bytes) > 12 * 1024 * 1024:
        return _err(413, "Image too large.")

    image_b64 = base64.b64encode(img_bytes).decode("utf-8")
    headers = {
        "Modal-Key": MODAL_PROXY_KEY,
        "Modal-Secret": MODAL_PROXY_SECRET,
        "Authorization": f"Bearer {FALCON_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {"image_b64": image_b64, "x": x, "y": y}
    t0 = time.perf_counter()
    async with httpx.AsyncClient(timeout=120, follow_redirects=True) as client:
        try:
            resp = await client.post(f"{MODAL_URL}/segment_point", headers=headers, json=payload)
        except Exception as e:
            return _err(502, f"{type(e).__name__}: {e}")
    elapsed = time.perf_counter() - t0
    log.info(f"modal {resp.status_code} in {elapsed:.1f}s")
    if resp.status_code != 200:
        return _err(resp.status_code, f"Modal: {resp.text[:300]}")

    data = resp.json()
    m = data["mask"]
    rle = m["rle"]
    coco_rle = {"size": rle["size"], "counts": rle["counts"].encode("utf-8")}
    mask_arr = mask_utils.decode(coco_rle).astype(np.uint8) * 255
    png_buf = io.BytesIO()
    Image.fromarray(mask_arr, mode="L").save(png_buf, format="PNG", optimize=True)
    return {
        "ok": True,
        "inference_time_ms": data["inference_time_ms"],
        "wall_time_ms": round(elapsed * 1000, 1),
        "mask": {
            "bbox": [round(v, 1) for v in m["bbox"]],
            "score": round(m["score"], 3),
            "area": m["area"],
            "mask_png_b64": base64.b64encode(png_buf.getvalue()).decode("ascii"),
        },
    }


@app.post("/segment")
async def segment(
    image: UploadFile = File(...),
    query: str = Form(""),
    box_threshold: float = Form(0.30),
    text_threshold: float = Form(0.25),
):
    if not all([MODAL_URL, MODAL_PROXY_KEY, MODAL_PROXY_SECRET, FALCON_API_KEY]):
        return _err(500, "Server not configured.")

    queries = [q.strip() for q in query.split(",") if q.strip()]
    if not queries:
        return _err(400, "Provide one or more comma-separated queries (e.g. 'chair, person, lamp').")

    img_bytes = await image.read()
    log.info(
        f"received: name={image.filename} size={len(img_bytes)}B "
        f"queries={queries}"
    )
    if len(img_bytes) > 12 * 1024 * 1024:
        return _err(413, "Image too large. Max 12 MB.")

    try:
        Image.open(io.BytesIO(img_bytes)).verify()
        pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    except Exception as e:
        log.error(f"image decode failed: {e!r}")
        return _err(400, f"Unsupported image format: {type(e).__name__}")

    image_b64 = base64.b64encode(img_bytes).decode("utf-8")
    headers = {
        "Modal-Key": MODAL_PROXY_KEY,
        "Modal-Secret": MODAL_PROXY_SECRET,
        "Authorization": f"Bearer {FALCON_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "image_b64": image_b64,
        "queries": queries,
        "box_threshold": box_threshold,
        "text_threshold": text_threshold,
    }

    t0 = time.perf_counter()
    log.info(f"POST {MODAL_URL}/predict")
    async with httpx.AsyncClient(timeout=300, follow_redirects=True) as client:
        try:
            resp = await client.post(
                f"{MODAL_URL}/predict", headers=headers, json=payload
            )
        except httpx.TimeoutException:
            return _err(504, f"Modal timed out after {time.perf_counter() - t0:.1f}s")
        except Exception as e:
            log.exception("request failed")
            return _err(502, f"{type(e).__name__}: {e}")

    elapsed = time.perf_counter() - t0
    log.info(f"modal {resp.status_code} in {elapsed:.1f}s (body={len(resp.content)}B)")
    if resp.status_code != 200:
        return _err(resp.status_code, f"Modal: {resp.text[:300]}")

    data = resp.json()
    W, H = pil_img.size

    # color masks by label so all "chair" masks share a color
    color_by_label: dict[str, str] = {}
    next_color = 0

    masks_out = []
    for i, m in enumerate(data["masks"]):
        rle = m["rle"]
        coco_rle = {"size": rle["size"], "counts": rle["counts"].encode("utf-8")}
        mask_arr = mask_utils.decode(coco_rle).astype(np.uint8) * 255
        png_buf = io.BytesIO()
        Image.fromarray(mask_arr, mode="L").save(png_buf, format="PNG", optimize=True)
        label = m["label"]
        if label not in color_by_label:
            color_by_label[label] = PALETTE[next_color % len(PALETTE)]
            next_color += 1
        masks_out.append({
            "id": i,
            "label": label,
            "bbox": [round(v, 1) for v in m["bbox"]],
            "area": m["area"],
            "score": round(m["score"], 3),
            "color": color_by_label[label],
            "mask_png_b64": base64.b64encode(png_buf.getvalue()).decode("ascii"),
        })

    log.info(
        f"ok: masks={len(masks_out)} detect={data.get('detect_ms')}ms "
        f"segment={data.get('segment_ms')}ms"
    )
    return {
        "ok": True,
        "inference_time_ms": data.get("inference_time_ms"),
        "detect_ms": data.get("detect_ms"),
        "segment_ms": data.get("segment_ms"),
        "wall_time_ms": round(elapsed * 1000, 1),
        "image_width": W,
        "image_height": H,
        "queries": data.get("queries", queries),
        "masks": masks_out,
    }
