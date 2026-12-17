"""
Optional FastAPI ASGI entrypoint for the AI Inference Microservice.
Uses the exact same ModelRegistryManager and inference core as `server.py`.
Run with: `uvicorn ai_service.fastapi_app:app --host 0.0.0.0 --port 8001`
"""

from __future__ import annotations

import base64
import io

import numpy as np
from PIL import Image

try:
    from fastapi import FastAPI, Header, HTTPException
    from pydantic import BaseModel

    from ai_service.server import REGISTRY, SERVICE_TOKEN

    app = FastAPI(title="MediScan AI Inference Service", version="1.0.0")

    class PredictRequest(BaseModel):
        image_png_b64: str
        model_key: str = "mediscan-cxr-gapcnn"
        version: str = "1.0.0"

    @app.get("/v1/health")
    def health():
        return {"status": "ok", "service": "mediscan-ai-inference", "loaded_models": len(REGISTRY.models)}

    @app.get("/v1/models")
    def list_models(x_service_token: str = Header(default="")):
        if x_service_token != SERVICE_TOKEN:
            raise HTTPException(status_code=401, detail="Unauthorized internal AI service request.")
        return {"models": REGISTRY.list_cards()}

    @app.post("/v1/predict")
    def predict(req: PredictRequest, x_service_token: str = Header(default="")):
        if x_service_token != SERVICE_TOKEN:
            raise HTTPException(status_code=401, detail="Unauthorized internal AI service request.")
        try:
            img_bytes = base64.b64decode(req.image_png_b64)
            gray_u8 = np.asarray(Image.open(io.BytesIO(img_bytes)).convert("L"), dtype=np.uint8)
            return REGISTRY.infer(gray_u8, model_key=req.model_key, version=req.version)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Inference failed: {exc}")
except ImportError:
    app = None
