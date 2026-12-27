"""Start the web UI on localhost.

    uv run run.py          # or: python run.py [port]
"""

from __future__ import annotations

import sys
import threading
import webbrowser
from pathlib import Path

import uvicorn


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    url = f"http://127.0.0.1:{port}"
    print(f"Local-German-stt -> {url}  (Ctrl+C to stop)")
    threading.Timer(2.0, webbrowser.open, args=(url,)).start()
    uvicorn.run("local_german_stt.app:app", host="127.0.0.1", port=port)


if __name__ == "__main__":
    main()
