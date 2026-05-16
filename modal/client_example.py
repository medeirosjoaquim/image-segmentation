"""
Usage:
  export MODAL_PROXY_KEY=wk-...
  export MODAL_PROXY_SECRET=ws-...
  export FALCON_API_KEY=<api-key>
  python client_example.py <endpoint_url> <image_path> <query>
"""

import os
import sys
import base64
import json

import requests
from pycocotools import mask as mask_utils


def main():
    proxy_key = os.environ.get("MODAL_PROXY_KEY")
    proxy_secret = os.environ.get("MODAL_PROXY_SECRET")
    api_key = os.environ.get("FALCON_API_KEY")

    missing = []
    if not proxy_key:
        missing.append("MODAL_PROXY_KEY")
    if not proxy_secret:
        missing.append("MODAL_PROXY_SECRET")
    if not api_key:
        missing.append("FALCON_API_KEY")
    if missing:
        print(f"Missing env vars: {', '.join(missing)}", file=sys.stderr)
        sys.exit(1)

    if len(sys.argv) != 4:
        print(
            f"Usage: {sys.argv[0]} <endpoint_url> <image_path> <query>",
            file=sys.stderr,
        )
        sys.exit(1)

    url = sys.argv[1].rstrip("/")
    image_path = sys.argv[2]
    query = sys.argv[3]

    with open(image_path, "rb") as f:
        image_b64 = base64.b64encode(f.read()).decode("utf-8")

    headers = {
        "Modal-Key": proxy_key,
        "Modal-Secret": proxy_secret,
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    payload = {
        "image_b64": image_b64,
        "query": query,
    }

    resp = requests.post(f"{url}/predict", headers=headers, json=payload)

    if resp.status_code == 401:
        body = resp.text
        if body.startswith("modal-http:"):
            print(f"Rejected at Modal proxy: {body}", file=sys.stderr)
        else:
            print(f"Rejected by application: {body}", file=sys.stderr)
        sys.exit(1)

    if resp.status_code == 413:
        print("Payload too large (413)", file=sys.stderr)
        sys.exit(1)

    if resp.status_code == 429:
        print("Rate limited (429)", file=sys.stderr)
        sys.exit(1)

    resp.raise_for_status()
    data = resp.json()

    print(f"Inference time: {data['inference_time_ms']} ms")
    print(f"Masks found: {len(data['masks'])}")
    if data["masks"]:
        m = data["masks"][0]
        print(f"First mask: label={m['label']}, bbox={m['bbox']}")
        rle = m["rle"]
        coco_rle = {"size": rle["size"], "counts": rle["counts"].encode("utf-8")}
        mask = mask_utils.decode(coco_rle)
        print(f"Mask shape: {mask.shape}")
        import numpy as np
        from PIL import Image

        Image.fromarray((mask * 255).astype(np.uint8)).save("mask_0.png")
        print("Saved mask_0.png")

    json.dump(data, open("result.json", "w"), indent=2)
    print("Saved result.json")


if __name__ == "__main__":
    main()
