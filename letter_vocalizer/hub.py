"""WebSocket connection hub and letter validation for real-time relay."""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
import re
from typing import Any

from fastapi import WebSocket

logger = logging.getLogger("letter_vocalizer.hub")

# Match a single alphabetic letter (ASCII or Unicode letter) without digits/symbols.
_SINGLE_LETTER_RE = re.compile(r"^[^\W\d_]$", re.UNICODE)


def normalize_letter(raw: Any) -> str:
    """Validate and normalize an incoming letter payload to a single uppercase letter.

    Raises ValueError if the value is not a single alphabetic letter.
    """
    if not isinstance(raw, str):
        raise ValueError("Letter must be a string.")
    cleaned = raw.strip()
    if len(cleaned) != 1 or not _SINGLE_LETTER_RE.match(cleaned):
        raise ValueError("Please enter a single letter (A–Z).")
    return cleaned.upper()


@dataclass(slots=True)
class LetterEvent:
    """Represents a validated letter transmission event."""

    letter: str
    previous_letter: str | None
    history: list[str]
    timestamp: str
    sequence: int

    def to_payload(self) -> dict[str, Any]:
        return {
            "type": "letter",
            "letter": self.letter,
            "previousLetter": self.previous_letter,
            "history": self.history,
            "timestamp": self.timestamp,
            "sequence": self.sequence,
        }


class ConnectionHub:
    """Coordinates real-time WebSocket communication between mobile and desktop clients."""

    def __init__(self, history_limit: int = 8) -> None:
        self._desktop_clients: set[WebSocket] = set()
        self._mobile_clients: set[WebSocket] = set()
        self._history: deque[str] = deque(maxlen=history_limit)
        self._current_letter: str | None = None
        self._previous_letter: str | None = None
        self._sequence: int = 0
        self._lock = asyncio.Lock()

    @property
    def desktop_count(self) -> int:
        return len(self._desktop_clients)

    @property
    def mobile_count(self) -> int:
        return len(self._mobile_clients)

    async def connect_desktop(self, websocket: WebSocket) -> None:
        """Accept a desktop display client, send current state, and notify mobile clients."""
        await websocket.accept()
        async with self._lock:
            self._desktop_clients.add(websocket)
            snapshot = {
                "type": "state",
                "letter": self._current_letter,
                "previousLetter": self._previous_letter,
                "history": list(self._history),
                "sequence": self._sequence,
            }
            desktop_count = len(self._desktop_clients)
            mobile_targets = list(self._mobile_clients)

        await self._safe_send(websocket, snapshot)
        await self._broadcast_presence(mobile_targets, desktop_count)

    async def disconnect_desktop(self, websocket: WebSocket) -> None:
        """Remove a desktop display client and update mobile accessibility status."""
        async with self._lock:
            self._desktop_clients.discard(websocket)
            desktop_count = len(self._desktop_clients)
            mobile_targets = list(self._mobile_clients)

        await self._broadcast_presence(mobile_targets, desktop_count)

    async def connect_mobile(self, websocket: WebSocket) -> None:
        """Accept a mobile sender client and send current desktop accessibility status."""
        await websocket.accept()
        async with self._lock:
            self._mobile_clients.add(websocket)
            desktop_count = len(self._desktop_clients)

        await self._safe_send(
            websocket,
            {
                "type": "presence",
                "desktopAccessible": desktop_count > 0,
                "desktopCount": desktop_count,
            },
        )

    async def disconnect_mobile(self, websocket: WebSocket) -> None:
        """Remove a mobile sender client."""
        async with self._lock:
            self._mobile_clients.discard(websocket)

    async def handle_mobile_message(self, websocket: WebSocket, raw_text: str) -> None:
        """Parse and validate a mobile client message, relay letters to desktops, and ack."""
        try:
            data = json.loads(raw_text)
        except json.JSONDecodeError:
            await self._safe_send(
                websocket,
                {"type": "error", "message": "Invalid JSON payload."},
            )
            return

        if not isinstance(data, dict):
            await self._safe_send(
                websocket,
                {"type": "error", "message": "Payload must be a JSON object."},
            )
            return

        msg_type = data.get("type", "letter")
        if msg_type == "ping":
            async with self._lock:
                desktop_count = len(self._desktop_clients)
            await self._safe_send(
                websocket,
                {
                    "type": "pong",
                    "desktopAccessible": desktop_count > 0,
                    "desktopCount": desktop_count,
                },
            )
            return

        if msg_type != "letter":
            await self._safe_send(
                websocket,
                {"type": "error", "message": f"Unsupported message type: {msg_type!r}."},
            )
            return

        try:
            letter = normalize_letter(data.get("letter"))
        except ValueError as exc:
            await self._safe_send(
                websocket,
                {"type": "error", "message": str(exc)},
            )
            return

        client_msg_id = data.get("clientId")
        async with self._lock:
            self._previous_letter = self._current_letter
            self._current_letter = letter
            self._history.appendleft(letter)
            self._sequence += 1
            event = LetterEvent(
                letter=self._current_letter,
                previous_letter=self._previous_letter,
                history=list(self._history),
                timestamp=datetime.now(timezone.utc).isoformat(),
                sequence=self._sequence,
            )
            desktop_targets = list(self._desktop_clients)

        delivered_count = await self._broadcast(desktop_targets, event.to_payload())

        await self._safe_send(
            websocket,
            {
                "type": "ack",
                "letter": event.letter,
                "sequence": event.sequence,
                "clientId": client_msg_id,
                "deliveredToDesktop": delivered_count > 0,
                "desktopCount": delivered_count,
                "timestamp": event.timestamp,
            },
        )

    async def _broadcast_presence(
        self, mobile_targets: list[WebSocket], desktop_count: int
    ) -> None:
        if not mobile_targets:
            return
        payload = {
            "type": "presence",
            "desktopAccessible": desktop_count > 0,
            "desktopCount": desktop_count,
        }
        await self._broadcast(mobile_targets, payload)

    async def _broadcast(
        self, targets: list[WebSocket], payload: dict[str, Any]
    ) -> int:
        if not targets:
            return 0
        results = await asyncio.gather(
            *(self._safe_send(ws, payload) for ws in targets),
            return_exceptions=False,
        )
        return sum(1 for ok in results if ok)

    async def _safe_send(self, websocket: WebSocket, payload: dict[str, Any]) -> bool:
        try:
            await websocket.send_json(payload)
            return True
        except Exception as exc:
            logger.debug("WebSocket send failed; cleaning up client: %s", exc)
            async with self._lock:
                self._desktop_clients.discard(websocket)
                self._mobile_clients.discard(websocket)
            return False
