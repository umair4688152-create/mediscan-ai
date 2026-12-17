"""
Optional FastAPI ASGI Application Wrapper.

Documents and exposes the FastAPI/OpenAPI interface for production uvicorn
deployments while delegating business logic to the same backend modules.
Run with: `uvicorn backend.fastapi_app:app --host 0.0.0.0 --port 8000`
"""

from __future__ import annotations

try:
    from fastapi import FastAPI
    from fastapi.staticfiles import StaticFiles
    from backend.db import init_db
    from backend.server import WEB_DIR

    app = FastAPI(
        title="MediScan AI – Medical Image Analysis Platform API",
        version="1.0.0",
        description="Clinical decision-support & educational research REST API.",
    )

    @app.on_event("startup")
    def _startup():
        init_db()

    @app.get("/api/health")
    def health():
        return {"status": "ok", "service": "mediscan-backend-fastapi"}

    if WEB_DIR.exists():
        app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")
except ImportError:
    app = None
