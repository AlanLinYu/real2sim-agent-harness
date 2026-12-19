"""
启动 Real2Sim Agent Harness Studio 本地极简暗色前端工作台。

用法：
    python scripts/run_studio.py --port 8765
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import webbrowser

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.web.studio_server import create_studio_server


def main() -> None:
    ap = argparse.ArgumentParser(description="Launch Real2Sim Agent Harness Studio local web UI.")
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--open", action="store_true", help="Open default browser automatically.")
    args = ap.parse_args()

    server, _ = create_studio_server(repo_root=ROOT, host=args.host, port=args.port)
    url = f"http://{args.host}:{args.port}"
    print(f"[Real2Sim Studio] Listening at {url}", flush=True)
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        print("[Real2Sim Studio] Server stopped.", flush=True)


if __name__ == "__main__":
    main()
