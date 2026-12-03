"""Automated tests for the Letter Display & Speech server and WebSocket hub."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from letter_vocalizer.hub import ConnectionHub, normalize_letter
from letter_vocalizer.server import create_app


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("a", "A"),
        ("Z", "Z"),
        ("  m  ", "M"),
        ("ñ", "Ñ"),
    ],
)
def test_normalize_letter_valid(raw: str, expected: str) -> None:
    assert normalize_letter(raw) == expected


@pytest.mark.parametrize(
    "raw",
    ["", "   ", "AB", "1", "!", "_", None, 42],
)
def test_normalize_letter_invalid(raw: object) -> None:
    with pytest.raises(ValueError):
        normalize_letter(raw)


def test_http_routes_and_ui_contracts() -> None:
    app = create_app(ConnectionHub())
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json() == {
        "status": "ok",
        "desktopClients": 0,
        "mobileClients": 0,
    }

    desktop = client.get("/")
    assert desktop.status_code == 200
    assert 'id="letter-display"' in desktop.text
    assert 'id="speech-indicator"' in desktop.text
    assert 'id="previous-letter"' in desktop.text
    assert 'id="speech-toggle"' in desktop.text
    assert 'id="volume-slider"' in desktop.text
    # Ensure desktop has no connection indicator markup.
    assert "connection-badge" not in desktop.text
    assert "Desktop Accessible" not in desktop.text

    mobile = client.get("/mobile")
    assert mobile.status_code == 200
    assert 'id="letter-input"' in mobile.text
    assert 'id="send-btn"' in mobile.text
    assert 'id="connection-badge"' in mobile.text
    assert 'id="feedback-banner"' in mobile.text

    for asset in (
        "/static/css/tokens.css",
        "/static/css/desktop.css",
        "/static/css/mobile.css",
        "/static/js/desktop.js",
        "/static/js/mobile.js",
    ):
        resp = client.get(asset)
        assert resp.status_code == 200


def test_websocket_realtime_relay_and_presence() -> None:
    app = create_app(ConnectionHub())
    client = TestClient(app)

    with client.websocket_connect("/ws/mobile") as mobile_ws:
        initial_presence = mobile_ws.receive_json()
        assert initial_presence == {
            "type": "presence",
            "desktopAccessible": False,
            "desktopCount": 0,
        }

        with client.websocket_connect("/ws/desktop") as desktop_ws:
            snapshot = desktop_ws.receive_json()
            assert snapshot["type"] == "state"
            assert snapshot["letter"] is None
            assert snapshot["previousLetter"] is None
            assert snapshot["history"] == []

            online_presence = mobile_ws.receive_json()
            assert online_presence == {
                "type": "presence",
                "desktopAccessible": True,
                "desktopCount": 1,
            }

            # Send first letter 'a' -> normalized to 'A'
            mobile_ws.send_json({"type": "letter", "letter": "a", "clientId": 1})
            desktop_msg = desktop_ws.receive_json()
            assert desktop_msg["type"] == "letter"
            assert desktop_msg["letter"] == "A"
            assert desktop_msg["previousLetter"] is None
            assert desktop_msg["history"] == ["A"]
            assert desktop_msg["sequence"] == 1

            ack1 = mobile_ws.receive_json()
            assert ack1["type"] == "ack"
            assert ack1["letter"] == "A"
            assert ack1["clientId"] == 1
            assert ack1["deliveredToDesktop"] is True

            # Send second letter 'b'
            mobile_ws.send_json({"type": "letter", "letter": "b", "clientId": 2})
            desktop_msg2 = desktop_ws.receive_json()
            assert desktop_msg2["letter"] == "B"
            assert desktop_msg2["previousLetter"] == "A"
            assert desktop_msg2["history"] == ["B", "A"]
            assert desktop_msg2["sequence"] == 2

            ack2 = mobile_ws.receive_json()
            assert ack2["letter"] == "B"
            assert ack2["sequence"] == 2

            # Repeated identical letter 'b' still transmits cleanly
            mobile_ws.send_json({"type": "letter", "letter": "B", "clientId": 3})
            desktop_msg3 = desktop_ws.receive_json()
            assert desktop_msg3["letter"] == "B"
            assert desktop_msg3["previousLetter"] == "B"
            assert desktop_msg3["sequence"] == 3
            mobile_ws.receive_json()

            # Invalid payloads return errors only to mobile without disrupting desktop
            mobile_ws.send_json({"type": "letter", "letter": "12"})
            err1 = mobile_ws.receive_json()
            assert err1["type"] == "error"

            mobile_ws.send_text("{not-json")
            err2 = mobile_ws.receive_json()
            assert err2["type"] == "error"

        # After desktop closes, mobile receives offline presence update
        offline_presence = mobile_ws.receive_json()
        assert offline_presence == {
            "type": "presence",
            "desktopAccessible": False,
            "desktopCount": 0,
        }
