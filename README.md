# Grounded SAM — segment images by text or click

Open-vocabulary image segmentation as a web app. Type what you want segmented (`chair, person, lamp`) and Grounding DINO finds the boxes; SAM 2.1 cuts the masks. Or flip into click mode and tap any point to get a mask there.

GPU runs serverless on Modal, billed per second. The frontend is a local FastAPI server with a vanilla JS canvas UI — no build step, no SPA framework.

![example with people and a chair](examples/example1.jpeg)
![example with multiple objects](examples/example2.jpeg)

## What it does

- **Text-prompted segmentation** — `chair, person, lamp` returns one mask per detected instance, color-grouped by label.
- **Click-to-segment** — click anywhere on the image, get a single mask for that point.
- **Cutout view** — toggle to see just the masks on a transparent background, then export PNG.
- **Tunable thresholds** — box and text confidence sliders for noisy queries.
- **Cold start** ~10s, **warm requests** ~300–500ms on L4.

## Architecture

- `modal/deploy.py` — Modal class `GroundedSAM` on an L4 GPU. Loads Grounding DINO (`IDEA-Research/grounding-dino-tiny`) and SAM 2.1 (`facebook/sam2.1-hiera-base-plus`) once per container, caches weights in a Modal Volume, runs detect-then-segment, returns masks as COCO RLE.
- `modal/web.py` — Modal ASGI app exposing `POST /predict` and `POST /segment_point`. Two-layer auth (Modal Proxy Auth + app Bearer token), per-IP rate limit, 12MB body cap, hard cap of 3 concurrent GPU containers.
- `frontend/server.py` — Local FastAPI. Proxies multipart uploads to Modal, decodes RLE → PNG, returns JSON.
- `frontend/static/` — Plain HTML/CSS/JS. Canvas draws original image + colored mask overlays + boxes.

Why two FastAPIs? The Modal-side API never sees the user's browser — the local server holds the proxy-auth credentials and forwards. That way the bearer token and Modal proxy keys never ship to the client.

## Prerequisites

- Python 3.12+
- A Modal account (free tier includes $30/month of compute, enough for this app under sporadic use)

## Setting up Modal — start to finish

If you have never used Modal before, do this once:

1. Create an account at [modal.com](https://modal.com/signup).
2. Install the CLI in any Python environment: `pip install modal`.
3. Authenticate the CLI to your account: `modal setup`. This opens a browser tab and writes a token to `~/.modal.toml`.

Then create the two things this app needs from Modal:

4. **Proxy Auth token** — protects the public endpoint URL from random scrapers. Create it at [modal.com/settings/proxy-auth-tokens](https://modal.com/settings/proxy-auth-tokens). You'll get a pair:
   - Token ID (starts with `wk-`) — goes into `MODAL_PROXY_KEY`
   - Token secret (starts with `ws-`) — goes into `MODAL_PROXY_SECRET`
   - Heads up: this is **not** the same as a Modal API key (`ak-...`). Make sure you're on the "Proxy Auth Tokens" page, not "API Tokens".

5. **App-level Bearer token** — a second layer of auth that the Modal function itself enforces. Generate a strong random string locally:
   ```bash
   python -c "import secrets; print(secrets.token_urlsafe(48))"
   ```
   Then store it as a Modal Secret named `falcon-perception-api-key` with key `API_KEY`:
   ```bash
   modal secret create falcon-perception-api-key API_KEY=<paste-the-string>
   ```
   Put the exact same string into your local `.env` as `FALCON_API_KEY` — the local frontend sends it, Modal validates it.

## Local setup

```bash
git clone <this-repo>
cd segmentapp

# Frontend deps
cd frontend
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
cd ..

# Env vars — copy the template and fill in
cp .env.example .env
# then edit .env
```

`.env` needs:

- `MODAL_URL` — the public endpoint URL. You'll get this from `modal deploy web.py` output (looks like `https://<username>--grounded-sam-api.modal.run`).
- `MODAL_PROXY_KEY` — the `wk-...` token ID from step 4 above.
- `MODAL_PROXY_SECRET` — the `ws-...` token secret from step 4 above.
- `FALCON_API_KEY` — the random string you generated in step 5 (must be ≥32 chars; Modal refuses to start otherwise).

`.env` is gitignored. Never commit it.

## Deploy and run

Deploy the backend (any time `modal/deploy.py` or `modal/web.py` changes):

```bash
cd modal
modal deploy deploy.py    # first time: 5–10 min while images build
modal deploy web.py       # prints MODAL_URL — copy it into .env
```

Run the local frontend:

```bash
cd frontend
.venv/bin/uvicorn server:app --host 127.0.0.1 --port 8000
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). Drop an image, type comma-separated queries, click Segment. The first request after a deploy pays the cold start (~10s); after that, requests are ~300–500ms warm. The GPU container stays alive for 10 minutes after the last request, then scales to zero.

## Costs

- L4 GPU at ~$0.80/hour, billed per second only while a container is running.
- `max_containers=3` caps the worst case at ~$2.40/hour even under load.
- `scaledown_window=600` (10 min idle before stopping) — change it in `modal/deploy.py` to tune the cost/latency trade-off.
- Modal's free $30/month covers normal sporadic-use bills.

To make cold starts disappear entirely, add `min_containers=1` to `@app.cls` in `deploy.py` — but that's ~$575/month for an always-on L4.

## Iteration

```bash
cd modal
modal serve web.py    # hot-reload mode; gives you a temporary URL
```

Watch backend logs:

```bash
modal app logs grounded-sam
```

## Tear down

```bash
modal app stop grounded-sam
modal volume rm grounded-sam-cache
modal secret rm falcon-perception-api-key
```

## Notes from building this

A few things that weren't obvious from the docs:

- The Modal `web.py` container imports symbols from `deploy.py`. Modal's auto-mount only picks up the entrypoint file by default — you have to call `.add_local_python_source("deploy")` on the image, otherwise the web container starts with `ModuleNotFoundError`.
- SAM 2.1 needs `torch>=2.10` for its `flex_attention` path. Older torch versions silently fall back to a kernel that allocates the full attention matrix and OOMs on anything larger than a T4 — pinning `torch==2.12.0` and using an L4 (Ada, native bf16) fixed it.
- Modal returns `303 See Other` to a polling URL on cold-start requests. `httpx.AsyncClient(follow_redirects=True)` is required or the frontend bubbles the 303 to the browser.
- AVIF and HEIC uploads need `pillow-avif-plugin` and `pillow-heif` registered at import time on both ends (frontend decoder + Modal container that decodes the exception).
- Validate the auth chain end-to-end with `curl` before debugging the UI. The Modal proxy-auth and the app bearer token are independent — getting one right while the other is wrong looks identical from the browser.
