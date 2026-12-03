# Letter Display & Speech Application — Setup & Usage Guide

A real-time mobile-to-desktop **Letter Display & Speech** web application built with **FastAPI**, **WebSockets**, and the **Web Speech API**.

## Architecture

- `app.py` — Server launcher that binds to `0.0.0.0` (so phones on the same Wi-Fi/LAN can connect) and prints both the Desktop and Mobile URLs.
- `letter_vocalizer/hub.py` — `ConnectionHub` managing WebSocket sessions, single-letter validation/normalization, recent letter history, and desktop presence updates for mobile clients.
- `letter_vocalizer/server.py` — FastAPI routes (`/`, `/mobile`, `/health`), static asset serving, and `/ws/desktop` + `/ws/mobile` WebSocket endpoints.
- `letter_vocalizer/static/` — Modular frontend assets (`desktop.html`, `mobile.html`, `css/tokens.css`, `css/desktop.css`, `css/mobile.css`, `js/desktop.js`, `js/mobile.js`).

## Setup

1. Ensure Python 3.10+ is installed, then install the web application dependencies:
   ```powershell
   pip install -r requirements-app.txt
   ```

## Running the Application

1. Start the real-time server from the repository root:
   ```powershell
   python app.py
   ```
   Optional flags:
   - `--port 8080` to use a custom port (default: `8000`)
   - `--host 0.0.0.0` to bind to all network interfaces (default: `0.0.0.0`)

2. **Open the Desktop Display** on your computer browser (Chrome, Edge, Safari, or Firefox):
   ```text
   http://localhost:8000/
   ```

3. **Open the Mobile Sender** on your phone (connected to the same Wi-Fi network) using the LAN URL printed in the terminal, for example:
   ```text
   http://<YOUR-PC-LAN-IP>:8000/mobile
   ```
   - The mobile header indicator will switch to **Desktop Accessible** once the desktop display page is open.
   - Type any letter (`A`–`Z`) and tap **Send** (or press **Enter**). The letter immediately animates onto the desktop display and is pronounced via browser Text-to-Speech.

> **Windows Firewall Note:** If your mobile browser cannot reach `http://<YOUR-PC-LAN-IP>:8000/mobile`, allow Python / TCP port `8000` on your **Private** Windows Defender Firewall profile, and verify both devices are on the same local Wi-Fi network (without AP/client isolation).

> **Browser Autoplay Audio Note:** Modern desktop browsers may pause speech synthesis until the page receives a user click. If prompted by the **Enable Browser Audio** button in the desktop control bar, click it once (or toggle the Speech/Volume control) to unlock audio.

## Running Automated Tests

```powershell
pytest tests/test_letter_app.py
```
