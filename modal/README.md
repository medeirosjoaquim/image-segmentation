# Falcon-Perception on Modal

Falcon-Perception (0.6B vision-language model) deployed as a serverless GPU endpoint on Modal. Accepts image + natural-language query, returns instance segmentation masks in COCO RLE format.

Two-layer auth (Modal Proxy Auth + app-level Bearer token) with a hard cost cap of 3 concurrent GPU containers.

## Prerequisites

- Python 3.11+
- `pip install modal`
- `modal setup`

## One-time secret setup (BEFORE deploy)

```bash
# Generate API key
python -c "import secrets; print(secrets.token_urlsafe(48))"
# Create Modal secret
modal secret create falcon-perception-api-key API_KEY=<paste>
# Create Proxy Auth Token at https://modal.com/settings/proxy-auth-tokens
```

## Deploy

```bash
cd modal
modal deploy deploy.py    # 5-10 min first time (downloads + snapshot)
modal deploy web.py
```

The first `predict` call after deploy triggers snapshot creation. Subsequent cold starts restore from it (~3 s vs ~10 s).

## Test

```bash
export MODAL_PROXY_KEY=wk-...
export MODAL_PROXY_SECRET=ws-...
export FALCON_API_KEY=<api-key>
python client_example.py <endpoint_url> img.jpg "cat"
```

## Wire to backend

Set these environment variables on your backend. Never expose them to the browser.

- `FALCON_MODAL_URL` — the deployed endpoint URL
- `FALCON_MODAL_PROXY_KEY` — Proxy Auth token ID (wk-...)
- `FALCON_MODAL_PROXY_SECRET` — Proxy Auth token secret (ws-...)
- `FALCON_API_KEY` — the application API key

## Iterate

```bash
modal serve web.py
```

## Warmup pattern

Before known traffic spikes, POST `/warmup` with auth to spin a container without paying for a real inference.

## Secret rotation

- **API key:** `modal secret create falcon-perception-api-key API_KEY=<new> --force` then update backend env then `modal deploy web.py`.
- **Proxy Auth:** Create new pair at settings, update backend, delete old pair.

## Costs

- T4 ~$0.59/hr, per-second billed.
- CPU snapshot gives ~3 s cold start.
- `max_containers=3` caps GPU spend at ~$1.77/hr worst case.
- $30/mo Starter credit covers typical sporadic-traffic bills.

## Tuning

- `scaledown_window` — idle time before container stops (default 120 s)
- `max_containers` — hard cap on concurrent GPU containers
- `RATE_LIMIT_PER_MINUTE` — env var on web function (default 20)
- `MAX_BODY` — request body size cap (default 12 MB)
- Want zero cold starts? Add `min_containers=1` to `@app.cls` — costs ~$425/mo for always-on T4.

## Monitoring

```bash
modal app logs falcon-perception
```

Snapshot status visible in the "Containers" tab in the Modal dashboard. Watch for repeated 401s/429s.

## Tear down

```bash
modal app stop falcon-perception
# Optionally:
modal volume rm falcon-perception-cache
modal secret rm falcon-perception-api-key
```
