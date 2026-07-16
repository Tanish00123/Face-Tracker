"""
serve.py
=========
Entry point for the Face Recognition API server.

Usage
-----
    python serve.py                     # port 8000
    python serve.py --port 9000         # custom port
    python serve.py --host 0.0.0.0      # expose on LAN
    python serve.py --reload            # hot-reload for development
"""

from __future__ import annotations

import argparse
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Face Recognition API Server (FastAPI + uvicorn)"
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument("--reload", action="store_true", help="Enable hot-reload (dev mode)")
    parser.add_argument("--workers", type=int, default=1, help="Number of uvicorn workers")
    args = parser.parse_args()

    import uvicorn
    from api.app import create_app

    print(f"""
  +=========================================+
  |    Face Recognition API  v1.0           |
  |    FastAPI + uvicorn + InsightFace      |
  +=========================================+
  Docs:   http://{args.host}:{args.port}/docs
  Health: http://{args.host}:{args.port}/health
""")

    if args.reload:
        # In reload mode, pass app as import string
        uvicorn.run(
            "api.app:create_app",
            host=args.host,
            port=args.port,
            reload=True,
            factory=True,
            log_level="info",
        )
    else:
        app = create_app()
        uvicorn.run(app, host=args.host, port=args.port, workers=args.workers, log_level="info")


if __name__ == "__main__":
    main()
