import modal
from deploy import app, GroundedSAM

web_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "fastapi[standard]>=0.115",
        "pydantic>=2.9",
        "pillow",
    )
    .add_local_python_source("deploy")
)

api_key_secret = modal.Secret.from_name("falcon-perception-api-key")


@app.function(
    image=web_image,
    secrets=[api_key_secret],
    max_containers=2,
    memory=512,
    cpu=1.0,
    scaledown_window=300,
)
@modal.concurrent(max_inputs=50)
@modal.asgi_app(requires_proxy_auth=True)
def api():
    import os
    import time
    import secrets as stdlib_secrets
    from collections import deque
    from threading import Lock

    from fastapi import Depends, FastAPI, HTTPException, Request
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import JSONResponse
    from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
    from pydantic import BaseModel, Field

    API_KEY = os.environ["API_KEY"]
    if len(API_KEY) < 32:
        raise RuntimeError("API_KEY too short; refusing to start")

    bearer = HTTPBearer(auto_error=False)

    def require_api_key(
        creds: HTTPAuthorizationCredentials | None = Depends(bearer),
    ):
        if creds is None or creds.scheme.lower() != "bearer":
            raise HTTPException(401, "missing bearer token")
        if not stdlib_secrets.compare_digest(creds.credentials, API_KEY):
            raise HTTPException(401, "invalid api key")

    RATE_LIMIT = int(os.environ.get("RATE_LIMIT_PER_MINUTE", "20"))
    _RATE: dict[str, deque] = {}
    _LOCK = Lock()

    def rate_limit(request: Request):
        ip = request.client.host
        now = time.time()
        with _LOCK:
            if ip not in _RATE:
                _RATE[ip] = deque()
            q = _RATE[ip]
            while q and q[0] < now - 60:
                q.popleft()
            if len(q) >= RATE_LIMIT:
                raise HTTPException(429, "rate limit exceeded")
            q.append(now)

    web = FastAPI(title="SAM2 Everything API")
    web.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    MAX_BODY = 12 * 1024 * 1024

    @web.middleware("http")
    async def cap_body(request: Request, call_next):
        cl = request.headers.get("content-length")
        if cl and int(cl) > MAX_BODY:
            return JSONResponse({"detail": "payload too large"}, status_code=413)
        return await call_next(request)

    class PredictRequest(BaseModel):
        image_b64: str = Field(..., max_length=15_000_000)
        queries: list[str] = Field(..., min_length=1, max_length=20)
        box_threshold: float = Field(0.30, ge=0.05, le=0.95)
        text_threshold: float = Field(0.25, ge=0.05, le=0.95)

    class PointRequest(BaseModel):
        image_b64: str = Field(..., max_length=15_000_000)
        x: float = Field(..., ge=0)
        y: float = Field(..., ge=0)

    @web.get("/health")
    def health():
        return {"status": "ok"}

    @web.post("/warmup", dependencies=[Depends(require_api_key)])
    def warmup():
        result = GroundedSAM().warmup.remote()
        return {"status": result}

    @web.post(
        "/predict",
        dependencies=[Depends(require_api_key), Depends(rate_limit)],
    )
    def predict(req: PredictRequest):
        try:
            result = GroundedSAM().predict.remote(**req.model_dump())
        except Exception as e:
            raise HTTPException(
                502, f"inference error: {type(e).__name__}: {e!r}"[:500]
            )
        return result

    @web.post(
        "/segment_point",
        dependencies=[Depends(require_api_key), Depends(rate_limit)],
    )
    def segment_point(req: PointRequest):
        try:
            result = GroundedSAM().segment_point.remote(**req.model_dump())
        except Exception as e:
            raise HTTPException(
                502, f"inference error: {type(e).__name__}: {e!r}"[:500]
            )
        return result

    return web
