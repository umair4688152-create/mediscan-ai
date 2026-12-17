"""
Single-Command Launcher for MediScan AI.

Starts the decoupled AI Inference Microservice (127.0.0.1:8001) and the
Main Backend & Medical SaaS Web App (127.0.0.1:8000) in separate server instances
communicating over HTTP REST.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR))

from ai_service.server import run_ai_service
from backend.config import HOST, PORT
from backend.server import run_backend_server


def main() -> None:
    ai_host = os.environ.get("AI_SERVICE_HOST", "127.0.0.1")
    ai_port = int(os.environ.get("AI_SERVICE_PORT", "8001"))

    ai_srv = run_ai_service(ai_host, ai_port)
    ai_thread = threading.Thread(target=ai_srv.serve_forever, daemon=True)
    ai_thread.start()
    print(f"[AI Service]  Running at http://{ai_host}:{ai_port}")

    time.sleep(0.3)
    backend_srv = run_backend_server(HOST, PORT)
    print(f"[Main Server] Running at http://{HOST}:{PORT}")
    print("Press Ctrl+C to stop both services.")
    try:
        backend_srv.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down MediScan AI services...")
        backend_srv.shutdown()
        ai_srv.shutdown()


if __name__ == "__main__":
    main()
