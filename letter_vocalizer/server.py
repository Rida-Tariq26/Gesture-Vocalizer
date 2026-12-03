"""FastAPI server and WebSocket endpoints for the Letter Display & Speech app."""

from __future__ import annotations

import logging
from pathlib import Path
import socket

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .hub import ConnectionHub

logger = logging.getLogger("letter_vocalizer.server")

STATIC_DIR = Path(__file__).resolve().parent / "static"


def get_local_ip() -> str:
    """Best-effort detection of the host's LAN IPv4 address for mobile access."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("8.8.8.8", 80))
        return str(sock.getsockname()[0])
    except OSError:
        try:
            return socket.gethostbyname(socket.gethostname())
        except OSError:
            return "127.0.0.1"
    finally:
        sock.close()


def create_app(hub: ConnectionHub | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    app = FastAPI(title="Letter Display & Speech", version="1.0.0")
    active_hub = hub or ConnectionHub()
    app.state.hub = active_hub

    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    @app.get("/desktop", include_in_schema=False)
    async def serve_desktop() -> FileResponse:
        return FileResponse(STATIC_DIR / "desktop.html", media_type="text/html")

    @app.get("/mobile", include_in_schema=False)
    async def serve_mobile() -> FileResponse:
        return FileResponse(STATIC_DIR / "mobile.html", media_type="text/html")

    @app.get("/health")
    async def health() -> JSONResponse:
        return JSONResponse(
            {
                "status": "ok",
                "desktopClients": active_hub.desktop_count,
                "mobileClients": active_hub.mobile_count,
            }
        )

    @app.websocket("/ws/desktop")
    async def desktop_ws(websocket: WebSocket) -> None:
        await active_hub.connect_desktop(websocket)
        try:
            while True:
                msg = await websocket.receive_text()
                if msg == "ping":
                    await websocket.send_json({"type": "pong"})
        except WebSocketDisconnect:
            pass
        except Exception as exc:
            logger.debug("Desktop WebSocket closed unexpectedly: %s", exc)
        finally:
            await active_hub.disconnect_desktop(websocket)

    @app.websocket("/ws/mobile")
    async def mobile_ws(websocket: WebSocket) -> None:
        await active_hub.connect_mobile(websocket)
        try:
            while True:
                raw_text = await websocket.receive_text()
                await active_hub.handle_mobile_message(websocket, raw_text)
        except WebSocketDisconnect:
            pass
        except Exception as exc:
            logger.debug("Mobile WebSocket closed unexpectedly: %s", exc)
        finally:
            await active_hub.disconnect_mobile(websocket)

    return app


app = create_app()
