"""Entry point to run the Letter Display & Speech web application."""

from __future__ import annotations

import argparse
import uvicorn

from letter_vocalizer.server import get_local_ip


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the real-time Letter Display & Speech server."
    )
    parser.add_argument(
        "--host",
        default="0.0.0.0",
        help="Host interface to bind (default: 0.0.0.0 for LAN mobile access).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="TCP port to listen on (default: 8000).",
    )
    parser.add_argument(
        "--reload",
        action="store_true",
        help="Enable auto-reload for development.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    lan_ip = get_local_ip()
    print("\n============================================================")
    print("  Letter Display & Speech Application")
    print("------------------------------------------------------------")
    print(f"  Desktop Display : http://localhost:{args.port}/")
    print(f"  Mobile Sender   : http://{lan_ip}:{args.port}/mobile")
    print("============================================================\n")

    uvicorn.run(
        "letter_vocalizer.server:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info",
    )


if __name__ == "__main__":
    main()
